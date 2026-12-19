"""Chapter 6. What RL really teaches.

Every number printed in drafts/09_ch06.md comes from this script or from FACTS.md.
Run: python code/ch06.py   (CPU, about 1 minute; section 7 runs Qwen2.5-0.5B-Instruct twice)
Writes images/ch06_fig_01..04.png and code/out/ch06_numbers.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES, OUT, Numbers, pass_at_k  # noqa: E402
from bookstyle import BLUE, GREEN, GREY, INK, ORANGE, apply, finish, new_fig  # noqa: E402
from toy_grpo import make_task, run_grpo  # noqa: E402

N = Numbers("ch06")
apply()
r4 = lambda x: round(float(x), 4)  # noqa: E731

# --------------------------------------------------------------------------
# 1. Hook: Qwen3-8B, RL vs on-policy distillation (FACTS F-66)
# --------------------------------------------------------------------------
N["qwen3_gpuh_ratio_rl_over_opd"] = round(17_920 / 1_800, 1)
N["qwen3_aime24_gap_points"] = round(74.4 - 67.6, 1)

# --------------------------------------------------------------------------
# 2. pass@k: the unbiased estimator (section 6.1)
# --------------------------------------------------------------------------
N["passk_n16_c4"] = {k: r4(pass_at_k(16, 4, k)) for k in (1, 4, 8)}
# Check by hand: pass@4 = 1 - C(12,4)/C(16,4)
N["passk_n16_c4_k4_by_hand"] = [math.comb(12, 4), math.comb(16, 4), r4(1 - math.comb(12, 4) / math.comb(16, 4))]
ch01 = json.loads((OUT / "ch01_numbers.json").read_text())["numbers"]
n1, c1 = ch01["rollouts"], ch01["rollouts_correct"]
N["battery_n_c"] = [n1, c1]
N["battery_passk"] = {k: r4(pass_at_k(n1, c1, k)) for k in (1, 4, 8, 16)}
N["naive_1-(1-p)^8_battery"] = r4(1 - (1 - c1 / n1) ** 8)

# --------------------------------------------------------------------------
# 3. The pass@k crossover on five toy questions (section 6.1)
# --------------------------------------------------------------------------
base = np.array([0.02, 0.10, 0.30, 0.00, 0.60])   # teaching values
rl = np.array([0.00, 0.40, 0.90, 0.00, 0.95])
pk = lambda p, k: (1 - (1 - p) ** k).mean()  # noqa: E731
for k in (1, 8, 64, 256):
    N[f"toy_pass@{k}_base_rl"] = [r4(pk(base, k)), r4(pk(rl, k))]
ks = np.unique(np.round(np.logspace(0, np.log10(256), 60)).astype(int))
cb = [pk(base, k) for k in ks]
cr = [pk(rl, k) for k in ks]
cross = next(int(k) for k, b_, r_ in zip(ks, cb, cr) if b_ > r_)
N["toy_crossover_k"] = cross
fig, ax = new_fig(h=4.2)
ax.plot(ks, cb, color=GREY, label="base model")
ax.plot(ks, cr, color=ORANGE, label="after RL")
ax.axvline(cross, color=GREY, lw=0.8, ls=":")
ax.text(cross * 1.08, 0.25, f"curves cross\nnear k = {cross}", fontsize=9, color=INK)
ax.set_xscale("log", base=2)
ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
ax.set_xlabel("k, answers allowed per question (log scale)")
ax.set_ylabel("pass@k, mean over five questions")
ax.set_ylim(0, 1)
ax.legend(loc="lower right")
finish(fig, ax, title="RL wins at pass@1 and loses at pass@256",
       subtitle="Five questions, teaching values: success rates before and after RL; exact pass@k",
       path=IMAGES / "ch06_fig_01.png")

# --------------------------------------------------------------------------
# 4. Entropy collapse on the toy GRPO task (section 6.2)
# --------------------------------------------------------------------------
H = lambda p: float(-(np.array(p) * np.log(p)).sum())  # noqa: E731
N["entropy_before_after"] = [r4(H([0.5, 0.3, 0.2])), r4(H([0.8, 0.15, 0.05]))]
N["entropy_uniform3"] = r4(math.log(3))
# Two of six candidates are right: two valid "methods" per prompt.
logits, rewards, lengths = make_task(n_prompts=64, k=6, seed=3, n_right=2, spread=1.0)
STEPS = 240
runs = {c: run_grpo(logits, rewards, lengths, steps=STEPS, batch=64, G=8, lr=0.5, std="sample",
                    seed=2, entropy_coef=c) for c in (0.0, 0.3)}
for c, lg in runs.items():
    e = np.array(lg["entropy"])
    drop = e[0] - e[-1]
    N[f"toy_entropy_coef{c}_start_end"] = [r4(e[0]), r4(e[-1])]
    N[f"toy_entropy_coef{c}_share_of_drop_first_1/12"] = r4((e[0] - e[STEPS // 12]) / drop)
    N[f"toy_entropy_coef{c}_accuracy_start_end"] = [r4(lg["accuracy"][0]), r4(lg["accuracy"][-1])]
    acc = np.array(lg["accuracy"])
    N[f"toy_entropy_coef{c}_share_of_gain_first_1/12"] = r4((acc[STEPS // 12] - acc[0]) / (acc[-1] - acc[0]))
# Within right answers: how often did the policy collapse onto one of the two methods?
pf = runs[0.0]["final_probs"]
right_share = pf[:, :2] / pf[:, :2].sum(1, keepdims=True)
N["toy_share_prompts_one_method_over_90pct"] = r4((right_share.max(1) > 0.9).mean())
pf2 = runs[0.3]["final_probs"]
rs2 = pf2[:, :2] / pf2[:, :2].sum(1, keepdims=True)
N["toy_share_prompts_one_method_over_90pct_coef0.3"] = r4((rs2.max(1) > 0.9).mean())

fig, ax = new_fig(h=4.2)
st = runs[0.0]["step"]
ax.plot(st, runs[0.0]["entropy"], color=ORANGE, label="no entropy bonus")
ax.plot(st, runs[0.3]["entropy"], color=BLUE, label="entropy bonus, coefficient 0.3")
ax.axvline(STEPS // 12, color=GREY, lw=0.8, ls=":")
ax.axhline(math.log(2), color=GREY, lw=0.8, ls="--")
ax.text(STEPS * 0.62, math.log(2) + 0.04, "ln 2: two right answers kept equally", fontsize=9, color=GREY)
ax.text(STEPS // 12 + 3, runs[0.0]["entropy"][0] * 0.95, "first 1/12\nof training", fontsize=9, color=GREY)
ax.set_xlabel("Training step")
ax.set_ylabel("Mean entropy per prompt (nats)")
ax.legend(loc="upper right")
finish(fig, ax, title="Entropy falls fast; a bonus keeps two right answers alive",
       subtitle="Toy GRPO: 64 prompts, 6 answers each (2 right), G = 8, sample std",
       path=IMAGES / "ch06_fig_02.png")

# --------------------------------------------------------------------------
# 5. Length: per-token push and DAPO's overlong penalty (section 6.3)
# --------------------------------------------------------------------------
def overlong(y, lmax=20480, lcache=4096):
    if y <= lmax - lcache:
        return 0.0
    if y <= lmax:
        return ((lmax - lcache) - y) / lcache
    return -1.0


N["overlong_penalty_16384_18432_20480_21000"] = [r4(overlong(v)) for v in (16384, 18432, 20480, 21000)]
N["grpo_per_token_penalty_100_vs_1000_tokens"] = [r4(1 / 100), r4(1 / 1000)]

# --------------------------------------------------------------------------
# 6. Parallel test-time compute: voting (section 6.4)
# --------------------------------------------------------------------------
def maj_binary(p, n):
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


N["majority5_p0.6"] = r4(maj_binary(0.6, 5))
N["majority5_p0.4"] = r4(maj_binary(0.4, 5))
N["majority31_p0.6_p0.4"] = [r4(maj_binary(0.6, 31)), r4(maj_binary(0.4, 31))]
N["majority25_p0.6_p0.4"] = [r4(maj_binary(0.6, 25)), r4(maj_binary(0.4, 25))]


def plurality_exact(p_right, n_wrong_values, n):
    """Exact accuracy of the most common answer among n samples, ties broken at random.

    The right answer has probability p_right; wrong answers are spread evenly over
    n_wrong_values values. For each count c of right answers, a small dynamic program
    gives the distribution of (largest wrong count, number of wrong values at that count).
    """
    from fractions import Fraction
    m = n_wrong_values
    total = Fraction(0)
    p = Fraction(p_right).limit_denominator(10 ** 6)
    for c in range(n + 1):
        w = n - c                                    # wrong samples
        # state: (samples placed, largest count, values at that count) -> sum of prod 1/k_i!
        states = {(0, 0, 0): Fraction(1)}
        for _ in range(m):
            nxt = {}
            for (used, mx, mult), val in states.items():
                for k in range(w - used + 1):
                    if k > mx:
                        key = (used + k, k, 1)
                    elif k == mx:
                        key = (used + k, mx, mult + 1)
                    else:
                        key = (used + k, mx, mult)
                    nxt[key] = nxt.get(key, 0) + val / math.factorial(k)
            states = nxt
        win = Fraction(0)
        for (used, mx, mult), val in states.items():
            if used != w:
                continue
            prob = val * math.factorial(w) / Fraction(m) ** w
            if c > mx:
                win += prob
            elif c == mx:
                win += prob / (mult + 1)
        total += math.comb(n, c) * p ** c * (1 - p) ** (n - c) * win
    return float(total)


ns = np.arange(1, 32, 2)
spread = [plurality_exact(0.4, 10, int(n)) for n in ns]
N["plurality_p0.4_10wrong_n1_5_31"] = [r4(spread[0]), r4(spread[2]), r4(spread[-1])]
N["plurality_p0.4_10wrong_n25"] = r4(spread[list(ns).index(25)])
fig, ax = new_fig(h=4.2)
ax.plot(ns, [maj_binary(0.6, n) for n in ns], color=GREEN, marker="o", ms=3, label="60% right, one wrong answer")
ax.plot(ns, [maj_binary(0.4, n) for n in ns], color=GREY, marker="o", ms=3, label="40% right, one wrong answer")
ax.plot(ns, spread, color=ORANGE, marker="o", ms=3, label="40% right, wrong answers spread over 10")
ax.set_xlabel("Samples voted on (N)")
ax.set_ylabel("Accuracy of the most common answer")
ax.set_ylim(0, 1.02)
ax.legend(loc="center right", fontsize=9)
finish(fig, ax, title="Voting amplifies whatever the samples already agree on",
       subtitle="Most common answer of N samples; exact, with ties broken at random",
       path=IMAGES / "ch06_fig_03.png")

# Price per solved task (teaching values): tokens per answer, accuracy, one price per token.
# The vote-of-5 accuracy is computed with the plurality model above (wrong answers spread over 10).
price_per_m = 10.0                                   # $ per million output tokens, teaching value
acc_vote5 = plurality_exact(0.55, 10, 5)
N["vote5_accuracy_from_p0.55"] = r4(acc_vote5)
for name, toks, acc in [("short", 800, 0.55), ("long_thinking", 6000, 0.85), ("vote5_short", 5 * 800, acc_vote5)]:
    N[f"cost_per_solved_{name}"] = round(toks * price_per_m / 1e6 / acc, 4)

# --------------------------------------------------------------------------
# 7. On-policy distillation, one real example (section 6.5)
# --------------------------------------------------------------------------
N["opd_token_adv_teacher0.2_student0.5"] = r4(math.log(0.2) - math.log(0.5))
import torch  # noqa: E402

from rrl import chat_ids, load_small_model, next_token_dist, token_logprobs  # noqa: E402

tok, model = load_small_model()
Q = ch01["question"]
HINT = " Hint: hours = energy (MWh) divided by power (MW), and 6 / 1.5 = 4."
N["teacher_hint"] = HINT.strip()
y = tok(ch01["greedy_answer"] + "<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"]
toks = [tok.decode([int(i)]) for i in y[0]]
lp_s = token_logprobs(model, chat_ids(tok, Q), y)
lp_t = token_logprobs(model, chat_ids(tok, Q + HINT), y)
adv = lp_t - lp_s
N["opd_student_reply"] = ch01["greedy_answer"]
N["opd_tokens"] = toks
N["opd_logp_student"] = [round(float(v), 3) for v in lp_s]
N["opd_logp_teacher"] = [round(float(v), 3) for v in lp_t]
N["opd_token_advantage"] = [round(float(v), 3) for v in adv]
N["opd_reverse_kl_estimate_sum"] = round(float((lp_s - lp_t).sum()), 3)
pre = tok("Answer: ", add_special_tokens=False, return_tensors="pt")["input_ids"]
four, six = tok("4", add_special_tokens=False)["input_ids"][0], tok("6", add_special_tokens=False)["input_ids"][0]
pt = next_token_dist(model, torch.cat([chat_ids(tok, Q + HINT), pre], 1))
ps_ = next_token_dist(model, torch.cat([chat_ids(tok, Q), pre], 1))
N["p_digit4_teacher_student"] = [r4(pt[four]), r4(ps_[four])]
N["p_digit6_teacher_student"] = [r4(pt[six]), r4(ps_[six])]

fig, ax = new_fig(h=4.2)
xs = np.arange(len(toks))
cols = [ORANGE if a < 0 else GREEN for a in adv]
ax.bar(xs, adv, color=cols)
for i, a in enumerate(adv):
    ax.text(i, a + (0.08 if a >= 0 else -0.25), f"{a:+.2f}", ha="center", fontsize=9, color=INK)
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xticks(xs, [repr(t)[1:-1] if t.strip() else "(space)" for t in toks])
ax.set_ylabel("log $\\pi_T$ − log $\\pi_S$ (nats)")
ax.set_ylim(-3.6, 1.0)
finish(fig, ax, title="A teacher grades each token; the wrong digit gets the blame",
       subtitle="Qwen2.5-0.5B-Instruct reply 'Answer: 6 hours.'; teacher = same model plus a hint",
       path=IMAGES / "ch06_fig_04.png")
N.save()
