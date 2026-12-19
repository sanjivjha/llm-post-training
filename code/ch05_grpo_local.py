"""Chapter 5 laptop notebook: a small GRPO run with TRL on GSM8K, on a CPU.

Source of notebooks/ch05_grpo_local.ipynb (built by code/make_local_notebook.py).
Runs on a laptop CPU, no GPU and no cloud. Qwen2.5-0.5B-Instruct with LoRA, 40 GRPO
steps of 2 questions x 8 answers on GSM8K questions with at most two calculations
(questions the model solves some of the time), and a correctness reward.
A first try that also paid 0.2 for the answer format hacked it: answers shrank to
about 11 tokens of bare "#### guess" within 8 steps (section 5.8), so the format
reward is off by default. Accuracy on 50 test questions is measured before and after, scored two ways:
strict (the answer must sit on a '#### <number>' line) and lenient (last number anywhere).

Versions: torch 2.16, transformers 5.27.1, trl 1.20.0, peft 0.22.0, datasets 5.2.0.
Set SMOKE=1 for a 2-step check with a tiny test model.
"""
# ---------------------------------------------------------------- 1. Settings
import json
import os
import re
import time

import torch

SMOKE = os.environ.get("SMOKE") == "1"
MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5" if SMOKE else "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REV = None if SMOKE else "7ae557604adf67be50417f59c2c2f167def9a775"
DATA_REV = "740312add88f781978c0658806c59bc2815b9866"   # openai/gsm8k, MIT
N_TRAIN = 80                        # training questions (40 steps x 2 questions, one pass)
N_EVAL = 4 if SMOKE else 50         # test questions, greedy, before and after
G = 8                               # group size: answers per question
Q_PER_STEP = 2                      # questions per step: 16 answers per step
MAX_STEPS_IN_SOLUTION = 2           # keep questions whose reference uses at most 2 calculations
FORMAT_REWARD = False               # True reproduces the hack of 5.8 (that run: lr 5e-5, G 4, all questions, 192 tokens)
MAX_NEW = 32 if SMOKE else 256      # tokens per answer
STEPS = 2 if SMOKE else 40          # optimizer steps
torch.manual_seed(0)
print("threads:", torch.get_num_threads())

# ---------------------------------------------------------------- 2. Data
from datasets import load_dataset

SYSTEM = ("Solve the problem. Think step by step, briefly. "
          "End with a line of the form '#### <number>'.")


def to_prompt(row):
    return {"prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": row["question"]}],
            "answer": row["answer"].split("####")[-1].strip().replace(",", "")}


gsm = load_dataset("openai/gsm8k", "main", revision=DATA_REV)
def easy(row):
    """Reference solution uses at most MAX_STEPS_IN_SOLUTION calculations (each marked <<...>>)."""
    return row["answer"].count("<<") <= MAX_STEPS_IN_SOLUTION


train = gsm["train"].filter(easy).shuffle(seed=0).select(range(N_TRAIN)).map(to_prompt)
test = gsm["test"].filter(easy).select(range(N_EVAL)).map(to_prompt)
print("easy questions:", sum(map(easy, gsm["train"])), "train,", sum(map(easy, gsm["test"])), "test")
print(len(gsm["train"]), len(gsm["test"]), train[0]["answer"])

# ---------------------------------------------------------------- 3. Rewards
STRICT = re.compile(r"####\s*\$?(-?[\d,]*\.?\d+)")
ANYNUM = re.compile(r"-?\d[\d,]*\.?\d*")


def strict_answer(text):
    m = STRICT.findall(text)
    return m[-1].replace(",", "") if m else None


def lenient_answer(text):
    m = ANYNUM.findall(text)
    return m[-1].replace(",", "").rstrip(".") if m else None


def same(got, ref):
    try:
        return got is not None and abs(float(got) - float(ref)) < 1e-6
    except ValueError:
        return False


def correctness_reward(completions, answer, **kwargs):
    """1.0 if the last '#### n' equals the reference number, else 0.0 (a verifiable reward)."""
    return [1.0 if same(strict_answer(c[0]["content"]), a) else 0.0
            for c, a in zip(completions, answer)]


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
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"])

# ---------------------------------------------------------------- 5. Accuracy before training


@torch.no_grad()
def accuracy(m, rows, max_new=MAX_NEW):
    """Greedy answers to `rows`; returns strict accuracy, lenient accuracy, mean length, tokens/s."""
    m.eval()
    strict = lenient = tokens = 0
    t0 = time.time()
    for i in range(0, len(rows), 10):
        batch = rows.select(range(i, min(i + 10, len(rows))))
        enc = tok.apply_chat_template([r["prompt"] for r in batch], add_generation_prompt=True,
                                      return_tensors="pt", padding=True, return_dict=True).to(m.device)
        out = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        tokens += int((gen != tok.pad_token_id).sum())
        for g, a in zip(tok.batch_decode(gen, skip_special_tokens=True), [r["answer"] for r in batch]):
            strict += same(strict_answer(g), a)
            lenient += same(lenient_answer(g), a)
    n = len(rows)
    return strict / n, lenient / n, tokens / n, tokens / (time.time() - t0)


BEFORE = "grpo_local_before.json"              # cached, so a resumed run skips this step
if os.path.exists(BEFORE):
    before = tuple(json.load(open(BEFORE)))
else:
    before = accuracy(model, test)
    json.dump(before, open(BEFORE, "w"))
print("before: strict {:.2f}, lenient {:.2f}, mean length {:.0f} tokens, {:.0f} tokens/s".format(*before))

# ---------------------------------------------------------------- 6. GRPO config
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

cfg = GRPOConfig(
    output_dir="grpo-gsm8k-local",
    num_generations=G,                      # G answers per question
    per_device_train_batch_size=G * Q_PER_STEP,   # 16 answers = 2 questions x 8 per step
    gradient_accumulation_steps=1,
    max_completion_length=MAX_NEW,
    temperature=1.0,                        # sample the policy itself
    learning_rate=3e-5,                     # LoRA on a short run; full fine-tuning uses ~1e-6
    beta=0.02,                              # > 0 so TRL logs "kl"; reference = adapter off
    epsilon=0.2, epsilon_high=0.28,         # clip-higher (DAPO)
    loss_type="dapo",                       # TRL default: token-level aggregation
    scale_rewards="group",                  # divide by the group's sample std (G - 1), + 1e-4
    max_steps=STEPS,
    logging_steps=1,
    save_strategy="steps", save_steps=5,    # a checkpoint every 5 steps, so a stopped run can resume
    save_total_limit=1,
    report_to="none",
    use_cpu=True,
    bf16=False,
    fp16=False,
    seed=0,
)


class Log(TrainerCallback):
    """Keeps every logged metric, so the curves can be plotted and saved."""

    def __init__(self):
        self.rows = []

    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            self.rows.append({"step": state.global_step, **logs})
            keep = ["reward", "frac_reward_zero_std", "kl", "completions/mean_length"]
            print(state.global_step, {k: round(v, 3) for k, v in logs.items() if k in keep}, flush=True)


log = Log()
rewards = [correctness_reward, format_reward] if FORMAT_REWARD else [correctness_reward]
trainer = GRPOTrainer(model=model, reward_funcs=rewards, args=cfg,
                      train_dataset=train, processing_class=tok, peft_config=lora, callbacks=[log])

# ---------------------------------------------------------------- 7. Train
from transformers.trainer_utils import get_last_checkpoint

last = get_last_checkpoint(cfg.output_dir) if os.path.isdir(cfg.output_dir) else None
t0 = time.time()
trainer.train(resume_from_checkpoint=last)   # None starts fresh; else picks up where it stopped
minutes = sum(r.get("step_time", 0) for r in trainer.state.log_history) / 60   # all sessions
print(f"trained {STEPS} steps in {minutes:.1f} min")

# ---------------------------------------------------------------- 8. Curves
import matplotlib.pyplot as plt
import pandas as pd

df = pd.DataFrame([r for r in trainer.state.log_history if "reward" in r])   # survives a resume
df.to_csv("grpo_local_log.csv", index=False)
cols = [c for c in ["reward", "frac_reward_zero_std", "kl", "completions/mean_length"] if c in df]
fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3))
for ax, c in zip(axes, cols):
    d = df[["step", c]].dropna()
    ax.plot(d["step"], d[c])
    ax.set_title(c, fontsize=9)
    ax.set_xlabel("step")
fig.tight_layout()
fig.savefig("grpo_local_curves.png", dpi=150)

# ---------------------------------------------------------------- 9. Accuracy after training
after = accuracy(trainer.model, test)
print("after:  strict {:.2f}, lenient {:.2f}, mean length {:.0f} tokens, {:.0f} tokens/s".format(*after))
json.dump({"before": before, "after": after, "train_minutes": minutes, "steps": STEPS,
           "threads": torch.get_num_threads(),
           "versions": {m.__name__: m.__version__ for m in
                        [torch, __import__("transformers"), __import__("trl"),
                         __import__("peft"), __import__("datasets")]}},
          open("grpo_local_numbers.json", "w"), indent=1)
