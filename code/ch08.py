"""Chapter 8. Running RL for real.

Every number printed in drafts/11_ch08.md comes from this script or from FACTS.md.
Run: python code/ch08.py   (CPU, about 1 to 2 minutes; section 4 loads Qwen2.5-0.5B-Instruct in
three precisions, one at a time, to keep memory under 3 GB)
Writes images/ch08_fig_01..03.png and code/out/ch08_numbers.json.
"""
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES, SMALL_MODEL, SMALL_MODEL_REV, Numbers  # noqa: E402
from bookstyle import BLUE, GREEN, GREY, INK, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from toy_grpo import make_task, run_grpo  # noqa: E402

N = Numbers("ch08")
apply()
r4 = lambda x: round(float(x), 4)  # noqa: E731

# --------------------------------------------------------------------------
# 1. Hook and published budgets (FACTS F-27, F-35)
# --------------------------------------------------------------------------
N["r1_total_gpuh"] = 101_000 + 5_000 + 41_000
N["r1_usd_per_gpuh"] = round(294_000 / 147_000, 2)
N["r1zero_gpuh_check"] = 64 * 8 * 198
N["r1zero_gpuh_per_step"] = round(101_000 / 10_400, 2)
N["r1zero_max_tokens_per_step_before_8.2k"] = 32 * 16 * 32_768
N["minimax_gpuh_3wk"] = 512 * 21 * 24
N["minimax_usd_per_gpuh"] = round(534_700 / (512 * 21 * 24), 2)

# --------------------------------------------------------------------------
# 2. Rollouts dominate: tokens per step and the straggler (section 8.1)
# --------------------------------------------------------------------------
PROMPTS, G, MEAN_LEN = 64, 8, 2000
N["tokens_per_step"] = PROMPTS * G * MEAN_LEN
# Teaching values: response lengths spread like a log-normal around 2,000 tokens, capped at 8,192.
rng = np.random.default_rng(8)
sigma = 0.6
lens = np.minimum(rng.lognormal(np.log(MEAN_LEN) - sigma ** 2 / 2, sigma, PROMPTS * G), 8192)
N["sim_lengths_mean_max"] = [round(float(lens.mean())), round(float(lens.max()))]
N["sim_decode_slot_utilization"] = r4(lens.sum() / (len(lens) * lens.max()))
# Assumptions for the time line (state them; replace with your own measurements)
PER_SEQ_TPS = 40.0       # tokens/s for one sequence while decoding in a large batch (assumption)
TRAIN_S = 90.0           # seconds for the training phase of one step (assumption)
gen_s = lens.max() / PER_SEQ_TPS
N["assume_per_seq_tps_train_s"] = [PER_SEQ_TPS, TRAIN_S]
N["sync_step_s"] = round(gen_s + TRAIN_S)
N["async_step_s"] = round(max(gen_s, TRAIN_S))
N["gen_s"] = round(gen_s)
N["async_speedup"] = round((gen_s + TRAIN_S) / max(gen_s, TRAIN_S), 2)

fig, ax = new_fig(h=3.6)
for row, mode in [(1, "sync"), (0, "async")]:
    t = 0.0
    for s in range(3):
        if mode == "sync":
            ax.barh(row, gen_s, left=t, color=BLUE, edgecolor="white")
            ax.barh(row, TRAIN_S, left=t + gen_s, color=ORANGE, edgecolor="white")
            t += gen_s + TRAIN_S
        else:
            ax.barh(row + 0.18, gen_s, left=s * gen_s, height=0.34, color=BLUE, edgecolor="white")
            ax.barh(row - 0.18, TRAIN_S, left=(s + 1) * gen_s, height=0.34, color=ORANGE, edgecolor="white")
ax.set_yticks([0, 1], ["asynchronous\n(one step stale)", "synchronous"])
ax.set_xlabel("Seconds (assumed throughput, teaching values)")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=BLUE, label="generate rollouts"), Patch(color=ORANGE, label="train on them")],
          loc="center right", fontsize=9)
ax.set_xlim(0, 1180)
ax.grid(axis="y", visible=False)
finish(fig, ax, title=f"Overlapping the two phases cuts a step from {N['sync_step_s']} s to {N['async_step_s']} s",
       subtitle="Three steps; async trains step n while it generates step n + 1 with the older policy",
       path=IMAGES / "ch08_fig_01.png")

# --------------------------------------------------------------------------
# 3. Truncated importance sampling (section 8.3)
# --------------------------------------------------------------------------
N["tis_ratio_0.30_over_0.10"] = r4(0.30 / 0.10)
N["tis_weight_C2"] = r4(min(0.30 / 0.10, 2.0))
N["tis_weight_C3_trl_default"] = r4(min(0.30 / 0.10, 3.0))
rr = np.linspace(0, 5, 501)
C = 2.0
fig, ax = new_fig(h=4.0)
ax.plot(rr, rr, color=LIGHT, lw=1.5, label="uncorrected ratio")
ax.plot(rr, np.minimum(rr, C), color=BLUE, label="truncate: min(ratio, C)")
ax.plot(rr, np.where(rr <= C, rr, 0), color=ORANGE, ls="--", label="mask: 0 above C")
ax.scatter([3.0], [2.0], color=INK, zorder=5)
ax.annotate("ratio 3 (0.30 / 0.10) -> weight 2", (3.0, 2.0), (2.6, 3.4), fontsize=9,
            arrowprops=dict(arrowstyle="->", color=GREY))
ax.set_xlabel("$\\pi_{train}$ / $\\pi_{sampler}$ for a sampled token")
ax.set_ylabel("Weight on its gradient")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, title="A cap keeps one mismatched token from dominating the step",
       subtitle="Truncated and masked importance weights with C = 2",
       path=IMAGES / "ch08_fig_02.png")

# --------------------------------------------------------------------------
# 4. A real training-inference mismatch: bf16 and fp16 against fp32
# --------------------------------------------------------------------------
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from rrl import chat_ids, token_logprobs  # noqa: E402

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(SMALL_MODEL, revision=SMALL_MODEL_REV)
ex = load_dataset("openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866")["train"][0]
x = chat_ids(tok, ex["question"])
y = tok(ex["answer"] + "<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"]
N["mismatch_response_tokens"] = int(y.shape[1])
lp = {}
for name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
    m = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, revision=SMALL_MODEL_REV, dtype=dt).eval()
    lp[name] = token_logprobs(m, x, y).astype(np.float64)
    del m
    gc.collect()
for name in ("bf16", "fp16"):
    d = lp["fp32"] - lp[name]            # log(pi_train / pi_sampler), trainer fp32, sampler lower precision
    N[f"mismatch_{name}_mean_abs_max_abs"] = [r4(np.abs(d).mean()), r4(np.abs(d).max())]
    N[f"mismatch_{name}_token_ratio_min_max"] = [r4(np.exp(d).min()), r4(np.exp(d).max())]
    N[f"mismatch_{name}_sequence_ratio"] = r4(np.exp(d.sum()))
N["mismatch_bf16_over_fp16_mean_abs"] = round(N["mismatch_bf16_mean_abs_max_abs"][0] /
                                               N["mismatch_fp16_mean_abs_max_abs"][0], 1)

# --------------------------------------------------------------------------
# 5. Budget a run in GPU-hours (section 8.5)
# --------------------------------------------------------------------------
GPUS, STEPS = 8, 500                     # teaching values for a small run
N["budget_sync_gpuh"] = round(STEPS * N["sync_step_s"] / 3600 * GPUS)
N["budget_async_gpuh"] = round(STEPS * N["async_step_s"] / 3600 * GPUS)
N["budget_sync_usd_at_2"] = round(N["budget_sync_gpuh"] * 2.0)
N["budget_ideal_gen_only_gpuh"] = round(STEPS * (lens.mean() / PER_SEQ_TPS) / 3600 * GPUS)

# Memory for the Chapter 5 laptop run (and a GPU fp16 base): full fine-tuning vs LoRA r = 16 on every linear layer (real config)
from transformers import AutoConfig  # noqa: E402

cfg = AutoConfig.from_pretrained(SMALL_MODEL, revision=SMALL_MODEL_REV)
hd = cfg.hidden_size // cfg.num_attention_heads
kv = cfg.num_key_value_heads * hd
shapes = [(cfg.hidden_size, cfg.hidden_size), (cfg.hidden_size, kv), (cfg.hidden_size, kv),
          (cfg.hidden_size, cfg.hidden_size), (cfg.hidden_size, cfg.intermediate_size),
          (cfg.hidden_size, cfg.intermediate_size), (cfg.intermediate_size, cfg.hidden_size)]
R = 16
lora = cfg.num_hidden_layers * sum(R * (i + o) for i, o in shapes)
P_ALL = 494_032_768                                   # FACTS F-120
N["config_layers_hidden_inter_kvdim"] = [cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, kv]
N["lora_r16_params"] = int(lora)
N["lora_share_of_model"] = r4(lora / P_ALL)
N["mem_full_ft_GB_16B_per_param"] = round(P_ALL * 16 / 1e9, 1)
N["mem_lora_GB_fp16_base_plus_16B_adapters"] = round((P_ALL * 2 + lora * 16) / 1e9, 2)
N["mem_lora_GB_fp32_base_plus_16B_adapters"] = round((P_ALL * 4 + lora * 16) / 1e9, 2)

# A failing run for comparison: the same toy task made too hard (right answer's logit lowered by 4)
logits_f, rewards_f, lengths_f = make_task(n_prompts=64, k=4, seed=0)
logits_f[:, 0] -= 4.0
bad = run_grpo(logits_f, rewards_f, lengths_f, steps=200, batch=16, G=8, lr=0.5, std="sample", seed=4)
N["fail_hard_initial_accuracy"] = r4(bad["accuracy"][0])
N["fail_hard_frac_zero_std_first10_last10"] = [r4(np.mean(bad["frac_reward_zero_std"][:10])),
                                               r4(np.mean(bad["frac_reward_zero_std"][-11:-1]))]
N["fail_hard_accuracy_step200"] = r4(bad["accuracy"][200])

# --------------------------------------------------------------------------
# 6. A monitoring dashboard from the toy GRPO run (section 8.6)
# --------------------------------------------------------------------------
logits, rewards, lengths = make_task(n_prompts=64, k=4, seed=0)
lg = run_grpo(logits, rewards, lengths, steps=200, batch=16, G=8, lr=0.5, std="sample", seed=4)
for k in ("reward", "frac_reward_zero_std", "entropy", "kl", "completions/mean_length", "reward_std"):
    v = np.array(lg[k])
    N[f"dash_{k}_first10_last10"] = [r4(v[:10].mean()), r4(v[-11:-1].mean())]

import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.8), sharex=True)
panels = [("reward", BLUE), ("reward_std", BLUE), ("frac_reward_zero_std", ORANGE),
          ("entropy", GREEN), ("kl", GREY), ("completions/mean_length", GREY)]
for a, (k, c) in zip(axes.flat, panels):
    v = np.array(lg[k][:-1], dtype=float)
    sm = np.convolve(v, np.ones(10) / 10, mode="valid")
    a.plot(lg["step"][:-1], v, color=LIGHT, lw=0.8)
    a.plot(lg["step"][9:-1], sm, color=c, lw=1.8)
    a.set_title(k, fontsize=9.5)
    a.tick_params(labelsize=8)
for a in axes[1]:
    a.set_xlabel("step", fontsize=9)
finish(fig, axes[0, 0], title="A healthy run: reward up, zero-std groups up, entropy down",
       subtitle="Toy GRPO, 64 prompts, TRL metric names; gray raw, color 10-step mean",
       path=IMAGES / "ch08_fig_03.png")
N.save()
