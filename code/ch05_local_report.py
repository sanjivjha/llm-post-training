"""Figure 5.5 and the section 5.8 numbers, from the saved laptop GRPO run.

Reads code/out/ch05_grpo_local_log.csv and ch05_grpo_local_numbers.json, written by
code/ch05_grpo_local.py (about two hours on 2 CPU cores). This script takes seconds.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from rrl import IMAGES  # noqa: E402
from bookstyle import GREEN, GREY, ORANGE, apply, finish, new_fig  # noqa: E402

OUT = Path(__file__).parent / "out"
apply()
d = pd.read_csv(OUT / "ch05_grpo_local_log.csv")
run = json.load(open(OUT / "ch05_grpo_local_numbers.json"))
C = "rewards/correctness_reward/mean"
N = {"acc_strict_before": run["before"][0], "acc_strict_after": run["after"][0],
     "acc_lenient_before": run["before"][1], "acc_lenient_after": run["after"][1],
     "mean_len_before": round(run["before"][2]), "mean_len_after": round(run["after"][2]),
     "tokens_per_s_before": round(run["before"][3]), "train_minutes": round(run["train_minutes"]),
     "mean_step_s": round(d["step_time"].mean())}
for a, b in [(1, 10), (31, 40)]:
    s = d[(d.step >= a) & (d.step <= b)]
    N[f"steps{a}_{b}"] = {"reward": round(s[C].mean(), 3),
                          "frac_zero_std": round(s["frac_reward_zero_std"].mean(), 3),
                          "clipped_ratio": round(s["completions/clipped_ratio"].mean(), 3),
                          "kl": round(s["kl"].mean(), 4)}
json.dump(N, open(OUT / "ch05_local_report.json", "w"), indent=1)
print(json.dumps(N, indent=1))

fig, ax = new_fig(h=4.2)
roll = d[C].rolling(5, min_periods=1).mean()
ax.plot(d["step"], d[C], color=GREY, marker="o", ms=3, lw=0.8, label="correct answers per step (16 samples)")
ax.plot(d["step"], roll, color=GREEN, lw=2.2, label="5-step average")
ax.plot(d["step"], d["completions/clipped_ratio"].rolling(5, min_periods=1).mean(), color=ORANGE, lw=1.6,
        ls="--", label="answers cut off at 256 tokens, 5-step average")
ax.set_xlabel("GRPO step")
ax.set_ylabel("Share of the step's 16 answers")
ax.set_ylim(0, 1)
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, title="40 GRPO steps on a CPU: strict accuracy 6% to 40%",
       subtitle="Qwen2.5-0.5B-Instruct, LoRA, easier GSM8K questions, 2 CPU cores",
       path=IMAGES / "ch05_fig_05.png")
