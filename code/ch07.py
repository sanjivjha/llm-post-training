"""Chapter 7. Agentic RL.

Every number printed in drafts/10_ch07.md comes from this script or from FACTS.md.
Run: python code/ch07.py   (CPU, under a minute; only the tokenizer of Qwen2.5-0.5B-Instruct is loaded)
Writes images/ch07_fig_01..03.png and code/out/ch07_numbers.json.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES, SMALL_MODEL, SMALL_MODEL_REV, Numbers, group_advantages, softmax  # noqa: E402
from bookstyle import BLUE, GREEN, GREY, INK, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402

N = Numbers("ch07")
apply()
r4 = lambda x: round(float(x), 4)  # noqa: E731

# --------------------------------------------------------------------------
# 1. Which tokens are trained in a multi-turn trajectory (section 7.1)
# --------------------------------------------------------------------------
seg = [("turn 1", 120, True), ("tool 1", 800, False), ("turn 2", 90, True),
       ("tool 2", 400, False), ("final", 60, True)]              # teaching values
total = sum(n for _, n, _ in seg)
trained = sum(n for _, n, t in seg if t)
N["traj_completion_tokens"] = total
N["traj_trained_tokens"] = trained
N["traj_trained_share"] = r4(trained / total)
# Without the mask, tool text would be trained as if the model wrote it:
N["traj_tool_share_if_unmasked"] = r4(1 - trained / total)

fig, ax = new_fig(h=3.4)
left = 0
for name, n, t in seg:
    ax.barh(0, n, left=left, color=ORANGE if t else LIGHT, edgecolor="white")
    ax.text(left + n / 2, 0, f"{name}\n{n}", ha="center", va="center", fontsize=9,
            color="white" if t else INK)
    left += n
ax.set_yticks([])
ax.set_xlabel("Tokens in the completion")
ax.set_xlim(0, total)
ax.grid(False)
finish(fig, ax, title=f"Only {trained} of {total} completion tokens carry the gradient",
       subtitle="Orange: tokens the model wrote (mask 1). Gray: tool output in the context (mask 0)",
       path=IMAGES / "ch07_fig_01.png")

# --------------------------------------------------------------------------
# 2. The same count on a real chat template (Qwen2.5-0.5B-Instruct tokenizer)
# --------------------------------------------------------------------------
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(SMALL_MODEL, revision=SMALL_MODEL_REV)
TOOLS = [
    {"type": "function", "function": {
        "name": "get_prices", "description": "Day-ahead prices in $/MWh for each hour of a day.",
        "parameters": {"type": "object", "properties": {"day": {"type": "string"}}, "required": ["day"]}}},
    {"type": "function", "function": {
        "name": "set_schedule", "description": "Submit one action per hour: 1 charge, 0 hold, -1 discharge.",
        "parameters": {"type": "object", "properties": {"plan": {"type": "array", "items": {"type": "integer"}}},
                       "required": ["plan"]}}},
]
msgs = [
    {"role": "user", "content": "Plan tomorrow's four-hour battery schedule for the most profit. "
                                "The battery holds 2 MWh, moves 1 MW, and starts empty."},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "get_prices", "arguments": {"day": "tomorrow"}}}]},
    {"role": "tool", "name": "get_prices", "content": json.dumps({"prices": [30, 25, 80, 95]})},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "set_schedule", "arguments": {"plan": [1, 1, -1, -1]}}}]},
    {"role": "tool", "name": "set_schedule", "content": json.dumps({"status": "accepted", "profit": 120})},
    {"role": "assistant", "content": "Charge in hours 1 and 2, discharge in hours 3 and 4. "
                                     "Expected profit: $120."},
]


def n_tokens(m):
    return len(tok.apply_chat_template(m, tools=TOOLS, tokenize=True, return_dict=True)["input_ids"])


counts, prev = [], n_tokens(msgs[:1])
N["real_prompt_tokens_with_tool_schema"] = prev
for i in range(1, len(msgs)):
    cur = n_tokens(msgs[: i + 1])
    counts.append((msgs[i]["role"], cur - prev))
    prev = cur
N["real_segment_tokens"] = counts
real_total = sum(c for _, c in counts)
real_trained = sum(c for r, c in counts if r == "assistant")
N["real_completion_trained_share"] = [real_total, real_trained, r4(real_trained / real_total)]

# --------------------------------------------------------------------------
# 3. The battery environment and its optimum (section 7.4)
# --------------------------------------------------------------------------
PRICES = np.array([30, 25, 80, 95])     # $/MWh, teaching values
CAP = 2                                  # MWh; 1 MW for 1 hour moves 1 MWh


def run_plan(plan):
    """Environment step loop: +1 charge, 0 hold, -1 discharge. Impossible moves act as hold.
    Returns per-hour cash flows in $."""
    soc, cash = 0, []
    for a, pr in zip(plan, PRICES):
        if a == 1 and soc < CAP:
            soc += 1
            cash.append(-pr)
        elif a == -1 and soc > 0:
            soc -= 1
            cash.append(pr)
        else:
            cash.append(0)
    return np.array(cash, dtype=float)


plans = list(itertools.product((1, 0, -1), repeat=4))
profit = np.array([run_plan(p).sum() for p in plans])
best = int(np.argmax(profit))
OPT = profit[best]
N["n_plans"] = len(plans)
N["opt_plan"] = list(plans[best])
N["opt_profit"] = OPT
N["naive_profit"] = run_plan((1, 0, -1, 0)).sum()
N["naive_reward"] = r4(run_plan((1, 0, -1, 0)).sum() / OPT)
N["worst_reward"] = r4(profit.min() / OPT)
N["share_plans_losing_money"] = r4((profit < 0).mean())

fig, ax = new_fig(h=4.0)
acts = {1: "charge", 0: "hold", -1: "discharge"}
cols = [BLUE if a == 1 else ORANGE for a in plans[best]]
ax.bar(range(1, 5), PRICES, color=cols)
for h, (pr, a) in enumerate(zip(PRICES, plans[best]), start=1):
    ax.text(h, pr + 2, f"${pr}\n{acts[a]}", ha="center", fontsize=9.5, color=INK)
ax.set_xticks(range(1, 5), [f"hour {h}" for h in range(1, 5)])
ax.set_ylabel("Price ($/MWh)")
ax.set_ylim(0, 118)
finish(fig, ax, title="Buy the two cheap hours, sell the two dear ones: $120",
       subtitle="Teaching values: 2 MWh battery, 1 MW, starts empty; best of 81 four-hour plans",
       path=IMAGES / "ch07_fig_02.png")

class BatteryEnv:
    """Environment in the shape TRL 1.20.0 accepts as environment_factory (FACTS F-145):
    tool methods with docstrings, reset(), and get_reward() for an environment-owned reward."""

    def reset(self, **kwargs):
        self.plan = None
        return None

    def get_prices(self, day: str) -> list:
        """Day-ahead prices for each hour.

        Args:
            day: The delivery day, for example "tomorrow".
        """
        return [int(p) for p in PRICES]

    def set_schedule(self, plan: list) -> str:
        """Submit the schedule.

        Args:
            plan: One action per hour: 1 charge, 0 hold, -1 discharge.
        """
        self.plan = tuple(int(a) for a in plan)
        return f"accepted; profit {run_plan(self.plan).sum():.0f}"

    def get_reward(self) -> float:
        return 0.0 if self.plan is None or len(self.plan) != 4 else float(run_plan(self.plan).sum() / OPT)


env = BatteryEnv()
env.reset()
N["env_get_prices"] = env.get_prices("tomorrow")
N["env_set_schedule_naive"] = env.set_schedule([1, 0, -1, 0])
N["env_reward_naive"] = r4(env.get_reward())

# --------------------------------------------------------------------------
# 4. Training the agent: outcome reward vs turn-level credit (section 7.3)
# --------------------------------------------------------------------------
P_IDX = np.array([[{1: 0, 0: 1, -1: 2}[a] for a in p] for p in plans])   # action index per hour
CASH = np.array([run_plan(p) for p in plans]) / OPT                         # per-hour reward


def expected_reward(z):
    p = softmax(z)                                  # 4 hours x 3 actions
    probs = np.prod(p[np.arange(4), P_IDX], axis=1)
    return float(probs @ CASH.sum(1)), float(probs[best])


def train(credit, steps=150, G=8, lr=0.5, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros((4, 3))
    curve = [expected_reward(z)[0]]
    for _ in range(steps):
        p = softmax(z)
        idx = np.array([[rng.choice(3, p=p[h]) for h in range(4)] for _ in range(G)])
        plan_ids = [plans.index(tuple({0: 1, 1: 0, 2: -1}[a] for a in row)) for row in idx]
        cash = CASH[plan_ids]                       # G x 4
        if credit == "outcome":
            A = np.repeat(group_advantages(cash.sum(1), "sample", eps=1e-4)[:, None], 4, 1)
        else:                                       # reward-to-go from each hour, normalized per hour
            rtg = np.cumsum(cash[:, ::-1], 1)[:, ::-1]
            A = np.stack([group_advantages(rtg[:, h], "sample", eps=1e-4) for h in range(4)], 1)
        grad = np.zeros_like(z)
        for g in range(G):
            for h in range(4):
                oh = -p[h].copy()
                oh[idx[g, h]] += 1
                grad[h] += A[g, h] * oh
        z += lr * grad / G
        curve.append(expected_reward(z)[0])
    return np.array(curve), expected_reward(z)[1]


SEEDS = 20
res = {}
for credit in ("outcome", "turn"):
    curves, popt = zip(*[train(credit, seed=s) for s in range(SEEDS)])
    res[credit] = np.mean(curves, 0)
    N[f"train_{credit}_reward_step0_25_50_150"] = [r4(res[credit][s]) for s in (0, 25, 50, 150)]
    N[f"train_{credit}_seeds_popt_over_0.9"] = int(sum(p_ > 0.9 for p_ in popt))
N["train_seeds"] = SEEDS
for credit in ("outcome", "turn"):
    N[f"train_{credit}_first_step_above_naive"] = int(np.argmax(res[credit] > N["naive_reward"]))
    N[f"train_{credit}_first_step_above_0.9"] = int(np.argmax(res[credit] > 0.9))
N["random_policy_reward"] = r4(res["outcome"][0])

fig, ax = new_fig(h=4.2)
ax.plot(res["outcome"], color=GREY, label="outcome reward on every hour")
ax.plot(res["turn"], color=ORANGE, label="turn-level: each hour's reward-to-go")
ax.axhline(N["naive_reward"], color=BLUE, ls=":", lw=1.2)
ax.text(100, N["naive_reward"] + 0.03, f"naive plan {N['naive_reward']:.3f}", color=BLUE, fontsize=9)
ax.set_xlabel("Training step (8 plans sampled per step)")
ax.set_ylabel("Expected reward (profit / $120)")
ax.set_ylim(-0.4, 1.05)
ax.legend(loc="lower right")
finish(fig, ax, title="With four turns, one final score already teaches the schedule",
       subtitle=f"Tabular policy, one softmax per hour; GRPO with G = 8; mean of {SEEDS} seeds",
       path=IMAGES / "ch07_fig_03.png")
N.save()
