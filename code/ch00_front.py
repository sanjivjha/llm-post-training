"""Front and back matter figures for 'LLM Post-Training: Rewarded to Reason'.

Draws the chapter map in Start here (images/start_fig_01.png) and the back-cover
figure (images/backcover.png, the pass@k crossover of Chapter 6). No data needed.
Run: python code/ch00_front.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES  # noqa: E402
from bookstyle import BLUE, GREY, INK, ORANGE, apply, finish, new_fig  # noqa: E402

apply()
LIGHT_BLUE, LIGHT_ORANGE = "#e8effc", "#fdece4"
ROWS = [
    ("Part I: the RL core", [("1. A model is a policy", "policy gradient, advantage"),
                             ("2. Where rewards come from", "checkers, rubrics, judges")]),
    ("Part II: learning from preferences", [("3. RLHF with PPO", "KL, critic, clipping"),
                                           ("4. DPO and its variants", "no reward model")]),
    ("Part III: reasoning and agents", [("5. GRPO", "verifiable rewards, variants"),
                                       ("6. What RL teaches", "pass@k, entropy, distillation"),
                                       ("7. Agentic RL", "tools, environments, credit")]),
]
fig, ax = plt.subplots(figsize=(7.6, 5.6))
ax.axis("off")
ax.grid(False)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
w, h = 30.0, 11.5
xs = [2, 35, 68]
ys = [76, 50, 24]
centers = {}
for (label, boxes), y in zip(ROWS, ys):
    ax.text(2, y + h + 4.2, label, fontsize=10, color=GREY, va="center")
    for (title, sub), x in zip(boxes, xs):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.4",
                                    fc=LIGHT_BLUE, ec=BLUE, lw=1.6))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.6,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8, color=GREY)
        centers[title[:1]] = (x, y)
x8, y8 = 35, 2
ax.add_patch(FancyBboxPatch((x8, y8), w, h, boxstyle="round,pad=0.3,rounding_size=1.4",
                            fc=LIGHT_ORANGE, ec=ORANGE, lw=1.6))
ax.text(x8 + w / 2, y8 + h * 0.64, "8. Running RL for real", ha="center", va="center", fontsize=8.6,
        fontweight="bold", color=INK)
ax.text(x8 + w / 2, y8 + h * 0.28, "cost, monitoring, go/no-go", ha="center", va="center",
        fontsize=8, color=GREY)
arr = dict(arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.5)
for row_y, n in zip(ys, (2, 2, 3)):
    for i in range(n - 1):
        ax.add_patch(FancyArrowPatch((xs[i] + w + 0.6, row_y + h / 2), (xs[i + 1] - 0.6, row_y + h / 2), **arr))
for xi, xe in [(xs[0] + w / 2, x8 + w * 0.2), (xs[1] + w / 2, x8 + w / 2), (xs[2] + w / 2, x8 + w * 0.8)]:
    ax.add_patch(FancyArrowPatch((xi, ys[2] - 0.8), (xe, y8 + h + 0.8), **arr))
fig.savefig(IMAGES / "start_fig_01.png", bbox_inches="tight")
plt.close(fig)
print("wrote", IMAGES / "start_fig_01.png")

# Back cover: the pass@k crossover (same teaching values as Chapter 6, section 6.1)
base = np.array([0.02, 0.10, 0.30, 0.00, 0.60])
rl = np.array([0.00, 0.40, 0.90, 0.00, 0.95])
ks = np.unique(np.round(np.logspace(0, np.log10(256), 60)).astype(int))
pk = lambda p, k: (1 - (1 - p) ** k).mean()  # noqa: E731
fig, ax = new_fig(h=4.0)
ax.plot(ks, [pk(base, k) for k in ks], color=GREY, label="base model")
ax.plot(ks, [pk(rl, k) for k in ks], color=ORANGE, label="after RL")
ax.set_xscale("log", base=2)
ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
ax.set_xlabel("Answers allowed per question")
ax.set_ylabel("Share of questions solved")
ax.set_ylim(0, 1)
ax.legend(loc="lower right")
finish(fig, ax, title="RL makes the first answer right more often",
       subtitle="and can lose answers the base model found only rarely",
       path=IMAGES / "backcover.png")
print("wrote", IMAGES / "backcover.png")
