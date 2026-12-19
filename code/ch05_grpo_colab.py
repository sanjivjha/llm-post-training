"""Chapter 5 GPU notebook: GRPO with TRL on GSM8K, free Colab T4.

Source of notebooks/ch05_grpo_colab.ipynb (built by code/make_colab_notebook.py).
Written 18 Dec 2026 against trl 1.20.0, peft 0.22.0, transformers 5.27.1,
datasets 5.2.0. NOT RUN ON A GPU by the book pipeline. The same code was run for
2 steps on CPU with a tiny test model (SMOKE=1) to check the code path only.

Set SMOKE=1 in the environment for the CPU check; leave it unset on Colab.
"""
# ---------------------------------------------------------------- 0. Install (Colab)
# !pip install -q "trl==1.20.0" "peft==0.22.0" "transformers==5.27.1" "datasets==5.2.0" "matplotlib"

# ---------------------------------------------------------------- 1. Settings
import os
import re
import time

import torch

SMOKE = os.environ.get("SMOKE") == "1"
MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5" if SMOKE else "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REV = None if SMOKE else "7ae557604adf67be50417f59c2c2f167def9a775"
DATA_REV = "740312add88f781978c0658806c59bc2815b9866"   # openai/gsm8k, MIT
N_TRAIN = 16 if SMOKE else 1000     # training questions
N_EVAL = 4 if SMOKE else 200        # test questions, greedy, before and after
G = 4 if SMOKE else 8               # group size: answers per question
MAX_NEW = 32 if SMOKE else 256      # tokens per answer
STEPS = 2 if SMOKE else 250         # optimizer steps (4 questions x G answers each)
GPU = torch.cuda.is_available()
HALF = True   # fp16 base weights on the GPU; set False (float32, slower) if sampling reports inf or nan
print("GPU:", torch.cuda.get_device_name(0) if GPU else "none (CPU)")

# ---------------------------------------------------------------- 2. Data
from datasets import load_dataset

SYSTEM = ("Solve the problem. Think step by step, briefly. "
          "End with a line of the form '#### <number>'.")


def to_prompt(row):
    return {"prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": row["question"]}],
            "answer": row["answer"].split("####")[-1].strip().replace(",", "")}


gsm = load_dataset("openai/gsm8k", "main", revision=DATA_REV)
train = gsm["train"].shuffle(seed=0).select(range(N_TRAIN)).map(to_prompt)
test = gsm["test"].select(range(N_EVAL)).map(to_prompt)
print(len(gsm["train"]), len(gsm["test"]), train[0]["answer"])

# ---------------------------------------------------------------- 3. Rewards
NUM = re.compile(r"####\s*\$?(-?[\d,]*\.?\d+)")


def extract(text):
    m = NUM.findall(text)
    return m[-1].replace(",", "") if m else None


def correctness_reward(completions, answer, **kwargs):
    """1.0 if the last '#### n' equals the reference number, else 0.0 (a verifiable reward)."""
    out = []
    for c, a in zip(completions, answer):
        got = extract(c[0]["content"])
        try:
            out.append(1.0 if got is not None and abs(float(got) - float(a)) < 1e-6 else 0.0)
        except ValueError:
            out.append(0.0)
    return out


def format_reward(completions, **kwargs):
    """0.2 if the reply ends with a '#### n' line (a format reward, small on purpose)."""
    return [0.2 if re.search(r"####\s*\$?-?[\d,]*\.?\d+\s*$", c[0]["content"].strip()) else 0.0
            for c in completions]


print(correctness_reward([[{"content": "so 18\n#### 18"}]], ["18"]),
      format_reward([[{"content": "so 18\n#### 18"}]]))

# ---------------------------------------------------------------- 4. Model and LoRA
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=MODEL_REV, dtype=torch.float16 if (GPU and HALF) else torch.float32)
if GPU:
    model.to("cuda")
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"])

# ---------------------------------------------------------------- 5. Baseline accuracy


@torch.no_grad()
def accuracy(m, rows, max_new=MAX_NEW):
    m.eval()
    right, tokens, t0 = 0, 0, time.time()
    for i in range(0, len(rows), 8):
        batch = rows.select(range(i, min(i + 8, len(rows))))
        prompts = [row["prompt"] for row in batch]
        enc = tok.apply_chat_template(prompts, add_generation_prompt=True,
                                      return_tensors="pt", padding=True, return_dict=True).to(m.device)
        out = m.generate(**enc, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        tokens += int((gen != tok.pad_token_id).sum())
        for g, a in zip(tok.batch_decode(gen, skip_special_tokens=True), [row["answer"] for row in batch]):
            got = extract(g)
            right += got is not None and abs(float(got) - float(a)) < 1e-6
    return right / len(rows), tokens / (time.time() - t0)


acc0, tps0 = accuracy(model, test)
print(f"before: greedy accuracy {acc0:.3f} on {len(test)} test questions; {tps0:.0f} tokens/s")

# ---------------------------------------------------------------- 6. GRPO config
from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback

cfg = GRPOConfig(
    output_dir="grpo-gsm8k",
    num_generations=G,                  # G answers per question
    per_device_train_batch_size=8,      # completions per micro-batch
    gradient_accumulation_steps=4,      # 32 completions = 4 questions x 8 per step
    max_completion_length=MAX_NEW,
    temperature=1.0,                    # sample the policy itself
    learning_rate=1e-5,                 # LoRA tolerates more than full fine-tuning (default 1e-6)
    beta=0.02,                          # > 0 so TRL computes and logs "kl"; reference = adapter off
    epsilon=0.2, epsilon_high=0.28,     # clip-higher (DAPO)
    loss_type="dapo",                   # TRL default: token-level aggregation
    scale_rewards="group",              # divide by the group's sample std (G - 1)
    reward_weights=[1.0, 1.0],          # correctness up to 1.0, format up to 0.2
    max_steps=STEPS,
    logging_steps=1 if SMOKE else 5,
    save_strategy="no",
    report_to="none",
    fp16=GPU,                           # T4 has no native bf16
    bf16=False,
    gradient_checkpointing=GPU,
    log_completions=False,
    seed=0,
)


class CSVLog(TrainerCallback):
    """Keeps every logged metric so the curves can be plotted and saved."""

    def __init__(self):
        self.rows = []

    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            self.rows.append({"step": state.global_step, **logs})


log = CSVLog()
trainer = GRPOTrainer(model=model, reward_funcs=[correctness_reward, format_reward], args=cfg,
                      train_dataset=train, processing_class=tok, peft_config=lora, callbacks=[log])

# ---------------------------------------------------------------- 7. Train
t0 = time.time()
trainer.train()
print(f"trained {STEPS} steps in {(time.time() - t0) / 60:.1f} min")

# ---------------------------------------------------------------- 8. Curves
import matplotlib.pyplot as plt
import pandas as pd

df = pd.DataFrame(log.rows)
df.to_csv("grpo_gsm8k_log.csv", index=False)
cols = [c for c in ["reward", "rewards/correctness_reward/mean", "kl", "entropy",
                    "completions/mean_length", "frac_reward_zero_std"] if c in df]
print(df[["step"] + cols].dropna().tail())
fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3))
for ax, c in zip(axes, cols):
    d = df[["step", c]].dropna()
    ax.plot(d["step"], d[c])
    ax.set_title(c, fontsize=9)
    ax.set_xlabel("step")
fig.tight_layout()
fig.savefig("grpo_gsm8k_curves.png", dpi=150)

# ---------------------------------------------------------------- 9. After training
acc1, tps1 = accuracy(trainer.model, test)
print(f"after: greedy accuracy {acc1:.3f} (before {acc0:.3f}); {tps1:.0f} tokens/s")
print("Record: date, GPU, versions, accuracy before/after, minutes, and the CSV.")
