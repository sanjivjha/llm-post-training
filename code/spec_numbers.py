"""Worked-example numbers fixed in research_notes/SPEC.md for Chapters 2 to 8.

Each chapter writer re-derives these in code/chNN.py (and may extend them); this
script exists so the spec's numbers are computed, not typed. Pure numpy, < 5 s.
Run: python code/spec_numbers.py   -> code/out/spec_numbers.json
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import Numbers, group_advantages, pass_at_k, softmax  # noqa: E402

N = Numbers("spec")
sig = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
r4 = lambda x: round(float(x), 4)  # noqa: E731

# ---------------------------------------------------------------- Chapter 2
# Bradley-Terry by hand
rA, rB = 1.2, 0.4
N["c2_bt_p"] = r4(sig(rA - rB))
N["c2_bt_loss"] = r4(-math.log(sig(rA - rB)))
N["c2_bt_grad_rA"] = r4(-(1 - sig(rA - rB)))
# Fit three scores from five comparisons (A>B twice, A>C, B>C, C>B); anchor r_C = 0
pairs = [(0, 1), (0, 1), (0, 2), (1, 2), (2, 1)]
r = np.zeros(3)
for _ in range(5000):
    g = np.zeros(3)
    for w, l in pairs:
        pw = sig(r[w] - r[l])
        g[w] += 1 - pw
        g[l] -= 1 - pw
    r += 0.1 * g / len(pairs) - 0.1 * 0.01 * r   # small L2 keeps A finite (A never loses)
    r -= r[2]
N["c2_bt_fit_scores_l2_0.01"] = [r4(v) for v in r]
N["c2_bt_fit_pB_beats_C"] = r4(sig(r[1] - r[2]))
# Rubric reward for a substation outage summary
w = np.array([3, 2, 2, 1, 1]); passed = np.array([1, 1, 0, 1, 0])
N["c2_rubric_score"] = r4((w * passed).sum() / w.sum())
# Reward hacking toy: three behaviours, a lenient checker (number anywhere) vs strict (last number)
true_r = np.array([0.5, 0.0, 0.0])      # answer once / list five numbers / refuse
proxy_r = np.array([0.5, 0.9, 0.0])
z = np.zeros(3)
curve = []
for step in range(61):
    p = softmax(z)
    curve.append((step, r4(p @ proxy_r), r4(p @ true_r)))
    z += 1.0 * p * (proxy_r - p @ proxy_r)          # exact expected policy gradient
N["c2_hack_step0_proxy_true"] = curve[0][1:]
N["c2_hack_step20_proxy_true"] = curve[20][1:]
N["c2_hack_step60_proxy_true"] = curve[60][1:]

# ---------------------------------------------------------------- Chapter 3
lp = np.array([-1.2, -0.5, -2.0, -0.1]); lref = np.array([-1.0, -0.9, -2.3, -0.1])
beta = 0.05
rt = -beta * (lp - lref); rt[-1] += 1.0
N["c3_per_token_rewards"] = [r4(v) for v in rt]
N["c3_seq_kl_k1"] = r4((lp - lref).sum())
logr = lref[0] - lp[0]; rho = math.exp(logr)
N["c3_k1_k2_k3_token1"] = [r4(-logr), r4(0.5 * logr ** 2), r4(rho - 1 - logr)]
# Estimators vs exact KL on a 3-way distribution
pi = np.array([0.6, 0.3, 0.1]); ref = np.array([0.5, 0.3, 0.2])
exact = float((pi * np.log(pi / ref)).sum())
lr_ = np.log(ref / pi)
N["c3_exact_kl"] = r4(exact)
N["c3_expect_k1_k2_k3"] = [r4((pi * -lr_).sum()), r4((pi * 0.5 * lr_ ** 2).sum()),
                           r4((pi * (np.exp(lr_) - 1 - lr_)).sum())]
# GAE with gamma = 1, lambda = 0.95
V = np.array([0.50, 0.55, 0.60, 0.80, 0.0]); gam, lam = 1.0, 0.95
delta = rt + gam * V[1:] - V[:-1]
A = np.zeros(4); run = 0.0
for t in reversed(range(4)):
    run = delta[t] + gam * lam * run
    A[t] = run
N["c3_gae_deltas"] = [r4(v) for v in delta]
N["c3_gae_adv"] = [r4(v) for v in A]
N["c3_gae_returns"] = [r4(v) for v in A + V[:-1]]
# PPO clip table, eps = 0.2
def ppo_obj(ratio, adv, eps=0.2):
    return min(ratio * adv, float(np.clip(ratio, 1 - eps, 1 + eps)) * adv)
N["c3_ppo_cases"] = {f"ratio={ra},A={a}": r4(ppo_obj(ra, a)) for ra, a in
                     [(1.3, 1), (0.7, 1), (1.3, -1), (0.7, -1), (1.1, 1)]}
# Memory for PPO-RLHF on a 7B model (bytes per parameter)
P = 7e9
train = 16   # bf16 weights 2 + bf16 grads 2 + fp32 master 4 + Adam m 4 + v 4
frozen = 2   # bf16 weights
N["c3_mem_trained_GB"] = round(P * train / 1e9)
N["c3_mem_frozen_GB"] = round(P * frozen / 1e9)
N["c3_mem_ppo_4models_GB"] = round(P * (2 * train + 2 * frozen) / 1e9)
N["c3_mem_grpo_beta0_GB"] = round(P * train / 1e9)
N["c3_mem_grpo_kl_GB"] = round(P * (train + frozen) / 1e9)

# ---------------------------------------------------------------- Chapter 4
b = 0.1
pc, rc, pr, rr = -12.0, -12.5, -15.0, -14.0
m = b * ((pc - rc) - (pr - rr))
N["c4_dpo_implicit_rewards"] = [r4(b * (pc - rc)), r4(b * (pr - rr))]
N["c4_dpo_margin"] = r4(m)
N["c4_dpo_loss"] = r4(-math.log(sig(m)))
N["c4_dpo_grad_weight"] = r4(sig(-m))
N["c4_dpo_loss_at_init"] = r4(math.log(2))
h = (pc - rc) - (pr - rr); tau = 0.1
N["c4_ipo_h"] = r4(h)
N["c4_ipo_loss"] = r4((h - 1 / (2 * tau)) ** 2)
Lc, Lr = 20, 25; bs, gs = 2.0, 1.0
N["c4_simpo_avg_logp"] = [r4(pc / Lc), r4(pr / Lr)]
N["c4_simpo_loss"] = r4(-math.log(sig(bs * (pc / Lc - pr / Lr) - gs)))
N["c4_kto_desirable_loss"] = r4(1 - sig(b * (pc - rc) - 0.0))

# ---------------------------------------------------------------- Chapter 5
N["c5_adv_1001_population"] = [r4(v) for v in group_advantages([1, 0, 0, 1], "population")]
N["c5_adv_1001_sample"] = [r4(v) for v in group_advantages([1, 0, 0, 1], "sample")]
N["c5_adv_1001_trl"] = [r4(v) for v in group_advantages([1, 0, 0, 1], "sample", eps=1e-4)]
g8 = [1, 1, 1, 0, 0, 0, 0, 0]
N["c5_adv_g8_3right_population"] = [r4(group_advantages(g8, "population")[i]) for i in (0, 3)]
N["c5_adv_g8_3right_sample"] = [r4(group_advantages(g8, "sample")[i]) for i in (0, 3)]
N["c5_adv_g8_3right_none"] = [r4(group_advantages(g8, "none")[i]) for i in (0, 3)]
N["c5_zero_var_prob"] = {f"p={p},G={G}": r4(p ** G + (1 - p) ** G)
                         for p, G in [(0.5, 8), (0.9, 8), (0.95, 8), (0.9, 16), (0.05, 16)]}
# Loss aggregation: two responses, 10 and 100 tokens, A = +1 and -1, G = 2
L1, L2, Lmax = 10, 100, 512
N["c5_tokweight_grpo"] = [r4(1 / L1 / 2), r4(-1 / L2 / 2)]
N["c5_tokweight_dapo"] = [r4(1 / (L1 + L2)), r4(-1 / (L1 + L2))]
N["c5_tokweight_drgrpo"] = [round(1 / (2 * Lmax), 6), round(-1 / (2 * Lmax), 6)]
N["c5_seqweight_grpo"] = [r4(0.5), r4(-0.5)]
N["c5_seqweight_dapo"] = [r4(L1 / (L1 + L2)), r4(-L2 / (L1 + L2))]
# Clipping: ratio 1.25, A > 0
N["c5_clip_eps0.2"] = r4(min(1.25, 1.2))
N["c5_cliphigher_eps0.28"] = r4(min(1.25, 1.28))
# GSPO sequence ratio
tok_logratio = np.array([0.10, -0.02, 0.05, 0.03])
N["c5_gspo_token_ratios"] = [r4(v) for v in np.exp(tok_logratio)]
N["c5_gspo_seq_ratio"] = r4(math.exp(tok_logratio.mean()))
# CISPO weight (TRL: min(ratio, eps_max) with stop-gradient; eps_max default 5.0)
N["c5_cispo_weights"] = {str(rt_): r4(min(rt_, 5.0)) for rt_ in (0.6, 1.6, 7.0)}
# KL k3 with beta 0.001 for one token
N["c5_k3_token"] = r4(math.exp(-0.2) - 1 + 0.2)
N["c5_beta_k3_beta0.001"] = round(0.001 * (math.exp(-0.2) - 1 + 0.2), 7)
# R1 cost per RL step
N["c5_r1zero_gpu_hours_check"] = 64 * 8 * 198
N["c5_r1zero_gpuh_per_step"] = round(101_000 / 10_400, 2)

# ---------------------------------------------------------------- Chapter 6
N["c6_passk_n16_c4"] = {k: r4(pass_at_k(16, 4, k)) for k in (1, 4, 8)}
base = np.array([0.02, 0.10, 0.30, 0.00, 0.60]); rl = np.array([0.00, 0.40, 0.90, 0.00, 0.95])
pk = lambda p, k: 1 - (1 - p) ** k  # noqa: E731
for k in (1, 8, 64, 256):
    N[f"c6_toy_pass@{k}_base_rl"] = [r4(pk(base, k).mean()), r4(pk(rl, k).mean())]
ent = lambda p: float(-(np.array(p) * np.log(p)).sum())  # noqa: E731
N["c6_entropy_before_after"] = [r4(ent([0.5, 0.3, 0.2])), r4(ent([0.8, 0.15, 0.05]))]
N["c6_majority5_p0.6"] = r4(sum(math.comb(5, k) * 0.6 ** k * 0.4 ** (5 - k) for k in (3, 4, 5)))
N["c6_majority5_p0.4"] = r4(sum(math.comb(5, k) * 0.4 ** k * 0.6 ** (5 - k) for k in (3, 4, 5)))
N["c6_opd_token_adv"] = r4(math.log(0.2) - math.log(0.5))
N["c6_qwen3_gpuh_ratio"] = round(17_920 / 1_800, 1)

# ---------------------------------------------------------------- Chapter 7
seg = {"turn1": 120, "tool1": 800, "turn2": 90, "tool2": 400, "final": 60}
model_tok = seg["turn1"] + seg["turn2"] + seg["final"]
N["c7_completion_tokens"] = sum(seg.values())
N["c7_trained_tokens"] = model_tok
N["c7_trained_share"] = r4(model_tok / sum(seg.values()))
prices = [30, 25, 80, 95]          # $/MWh, four hours (teaching values)
best = None
for plan in itertools.product((-1, 0, 1), repeat=4):   # +1 charge 1 MWh, -1 discharge, 0 hold
    soc, ok, cash = 0, True, 0
    for a, pr_ in zip(plan, prices):
        soc += a
        if soc < 0 or soc > 2:
            ok = False
            break
        cash -= a * pr_
    if ok and (best is None or cash > best[0]):
        best = (cash, plan)
N["c7_battery_opt_profit"] = best[0]
N["c7_battery_opt_plan"] = list(best[1])
N["c7_reward_naive_plan"] = r4((-(1 * 30) + 1 * 80) / best[0])   # charge h1, discharge h3 only

# ---------------------------------------------------------------- Chapter 8
G, prompts, mean_len = 8, 64, 2000
N["c8_tokens_per_step"] = G * prompts * mean_len
N["c8_tis_weight"] = r4(min(0.30 / 0.10, 2.0))
N["c8_r1_total_gpuh"] = 101_000 + 5_000 + 41_000
N["c8_minimax_gpuh_3wk"] = 512 * 21 * 24

N.save()
