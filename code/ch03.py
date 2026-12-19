"""Chapter 3. RLHF with PPO.

Every number printed in drafts/06_ch03.md comes from this script.
Run: python code/ch03.py   (CPU, about 1 minute after the model is cached)
Writes images/ch03_fig_01..03.png and code/out/ch03_numbers.json.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES, Numbers, chat_ids, load_small_model, softmax  # noqa: E402
from bookstyle import BLUE, GREEN, GREY, INK, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402

N = Numbers("ch03")
apply()
T0 = time.time()
r4 = lambda v: round(float(v), 4)  # noqa: E731

# --------------------------------------------------------------------------
# 1. The KL-shaped reward, token by token (3.1)
# --------------------------------------------------------------------------
lp = np.array([-1.2, -0.5, -2.0, -0.1])         # log pi_theta of the four sampled tokens (teaching values)
lref = np.array([-1.0, -0.9, -2.3, -0.1])       # log pi_ref of the same tokens
beta, r_final = 0.05, 1.0
rt = -beta * (lp - lref)
rt[-1] += r_final
N["kl_logratio_per_token"] = [r4(v) for v in lp - lref]
N["kl_shaped_rewards"] = [r4(v) for v in rt]
N["kl_seq_k1"] = r4((lp - lref).sum())
N["kl_total_shaped_reward"] = r4(rt.sum())
N["kl_total_check"] = r4(r_final - beta * (lp - lref).sum())

# --------------------------------------------------------------------------
# 2. Estimating KL from samples: k1, k2, k3 (3.2)
# --------------------------------------------------------------------------
logr = lref[0] - lp[0]                           # log rho with rho = pi_ref / pi_theta
rho = math.exp(logr)
N["k_token1_log_rho"] = r4(logr)
N["k_token1_k1_k2_k3"] = [r4(-logr), r4(0.5 * logr ** 2), r4(rho - 1 - logr)]
pi = np.array([0.6, 0.3, 0.1]); ref = np.array([0.5, 0.3, 0.2])
lr_ = np.log(ref / pi)
k1, k2, k3 = -lr_, 0.5 * lr_ ** 2, np.exp(lr_) - 1 - lr_
N["k_exact_kl"] = r4((pi * np.log(pi / ref)).sum())
N["k_expect_k1_k2_k3"] = [r4(pi @ k1), r4(pi @ k2), r4(pi @ k3)]
N["k_values_per_token_k1"] = [r4(v) for v in k1]
N["k_values_per_token_k3"] = [r4(v) for v in k3]
rng = np.random.default_rng(3)
draws = rng.choice(3, size=(20000, 16), p=pi)    # 20,000 estimates, each from 16 sampled tokens
for name, k in (("k1", k1), ("k2", k2), ("k3", k3)):
    est = k[draws].mean(axis=1)
    N[f"k_sim16_{name}_mean_std"] = [r4(est.mean()), r4(est.std())]
N["k_sim16_k1_share_negative"] = r4((k1[draws].mean(axis=1) < 0).mean())

# --------------------------------------------------------------------------
# 3. The critic and GAE (3.3)
# --------------------------------------------------------------------------
V = np.array([0.50, 0.55, 0.60, 0.80, 0.0])     # critic values, terminal value 0 (teaching values)


def gae(rew, V, gam=1.0, lam=0.95):
    delta = rew + gam * V[1:] - V[:-1]
    A = np.zeros(len(rew)); run = 0.0
    for t in reversed(range(len(rew))):
        run = delta[t] + gam * lam * run
        A[t] = run
    return delta, A


delta, A = gae(rt, V)
N["gae_deltas"] = [r4(v) for v in delta]
N["gae_adv_lam0.95"] = [r4(v) for v in A]
N["gae_returns_lam0.95"] = [r4(v) for v in A + V[:-1]]
N["gae_adv_lam0"] = [r4(v) for v in gae(rt, V, lam=0.0)[1]]
N["gae_adv_lam1"] = [r4(v) for v in gae(rt, V, lam=1.0)[1]]
N["gae_reward_to_go"] = [r4(rt[t:].sum()) for t in range(4)]

# --------------------------------------------------------------------------
# 4. The clipped objective, and Chapter 1's oversized step seen as ratios (3.4)
# --------------------------------------------------------------------------
def ppo_obj(ratio, adv, eps=0.2):
    return min(ratio * adv, float(np.clip(ratio, 1 - eps, 1 + eps)) * adv)


cases = [(1.3, 1), (0.7, 1), (1.3, -1), (0.7, -1), (1.1, 1)]
N["clip_cases"] = {f"ratio={a},A={b}": r4(ppo_obj(a, b)) for a, b in cases}
N["clip_cases_gradient_flows"] = {f"ratio={a},A={b}": not ((b > 0 and a > 1.2) or (b < 0 and a < 0.8))
                                  for a, b in cases}

fig, axes = new_fig(1, 2, h=3.8, sharey=False)
rr = np.linspace(0.4, 1.6, 300)
for ax, adv, col, lab in ((axes[0], 1.0, BLUE, "A > 0 (A = +1)"), (axes[1], -1.0, ORANGE, "A < 0 (A = −1)")):
    ax.plot(rr, rr * adv, color=LIGHT, lw=2, label="Unclipped ρA")
    ax.plot(rr, [ppo_obj(v, adv) for v in rr], color=col, label="PPO objective")
    ax.axvspan(0.8, 1.2, color="#f2f2ee", zorder=0)
    ax.set_xlabel("Ratio ρ = π_θ / π_old")
    ax.set_title(lab, fontsize=11)
    ax.legend(loc="upper left" if adv > 0 else "lower left", fontsize=8.5)
axes[0].set_ylabel("Objective for one token")
finish(fig, axes[0], title="Clipping removes the incentive to move a token past 1 ± ε",
       subtitle="PPO clipped objective, ε = 0.2 (shaded band); flat parts give zero gradient",
       path=IMAGES / "ch03_fig_02.png")

import torch  # noqa: E402

tok, model = load_small_model()
QUESTION = ("A grid battery stores 6 MWh and discharges at a steady 1.5 MW. "
            "How many hours does a full discharge take? "
            "Reply in one sentence that ends with 'Answer: <number>'.")
prompt_ids = chat_ids(tok, QUESTION)
n_prompt = prompt_ids.shape[1]
resp = {"four": "Answer: 4 hours.<|im_end|>", "six": "Answer: 6 hours.<|im_end|>"}
rid = {k: tok(v, add_special_tokens=False, return_tensors="pt")["input_ids"] for k, v in resp.items()}


def tok_logp(r, grad=False):
    ids = torch.cat([prompt_ids, r], dim=1)
    with torch.set_grad_enabled(grad):
        lp_ = torch.log_softmax(model(ids).logits[0, :-1].float(), dim=-1)
        return lp_[n_prompt - 1:].gather(1, ids[0, n_prompt:, None])[:, 0]


old = {k: tok_logp(v).numpy() for k, v in rid.items()}


def sgd_hook(q):
    """Chapter 1's step (learning rate 1e-5), applied to each parameter as soon as its gradient
    is complete, then the gradient is freed: same update, about 2 GB less peak memory."""
    with torch.no_grad():
        q -= 1e-5 * q.grad
    q.grad = None


hooks = [q.register_post_accumulate_grad_hook(sgd_hook) for q in model.parameters()]
loss = -(0.5 * tok_logp(rid["four"], True).sum() + (-0.5) * tok_logp(rid["six"], True).sum()) / 2
loss.backward()
for hk in hooks:
    hk.remove()
new = {k: tok_logp(v).numpy() for k, v in rid.items()}
N["real_tokens"] = [tok.decode([int(i)]) for i in rid["four"][0]]
for k in ("four", "six"):
    ratios = np.exp(new[k] - old[k])
    N[f"real_ratios_{k}"] = [round(float(v), 3) for v in ratios]
    N[f"real_seq_ratio_{k}"] = float(f"{math.exp((new[k] - old[k]).sum()):.3g}")
    N[f"real_tokens_outside_clip_{k}"] = int(((ratios > 1.2) | (ratios < 0.8)).sum())
N["real_ratio_digit_four"] = round(float(np.exp(new["four"][3] - old["four"][3])), 3)
N["real_ratio_digit_six"] = round(float(np.exp(new["six"][3] - old["six"][3])), 3)
del model

# --------------------------------------------------------------------------
# 5. A full PPO-RLHF loop on a toy sequence policy (3.5)
# --------------------------------------------------------------------------
# Three tokens (a, b, c), responses of three tokens. The policy is a table of logits per position t;
# the critic is a table indexed by (t, number of a's so far), which is all of the prefix that matters
# for the reward. Both tables are small enough to print.
# Reward model: r(y) = (number of a's) / 3. Reference policy: P(a, b, c) = (0.2, 0.5, 0.3) at every position.
VOC, T = 3, 3
ref_p = np.array([0.2, 0.5, 0.3])
ref_logits = np.tile(np.log(ref_p), (T, 1))
all_seqs = [(i, j, k) for i in range(VOC) for j in range(VOC) for k in range(VOC)]


def rm(y):
    return y.count(0) / 3.0


def seq_stats(theta):
    """Exact expected RM reward and sequence KL(pi || ref) by enumerating all 27 responses."""
    er, kl = 0.0, 0.0
    for y in all_seqs:
        lp_, lr0 = 0.0, 0.0
        for t in range(T):
            s = t
            lp_ += math.log(softmax(theta[s])[y[t]]); lr0 += math.log(ref_p[y[t]])
        p = math.exp(lp_)
        er += p * rm(y); kl += p * (lp_ - lr0)
    return er, kl


def ppo_rlhf(beta, iters=150, batch=64, epochs=4, mb=16, eps=0.2, lr=2.0, vlr=0.5, seed=0,
             critic_sees_count=True):
    rng = np.random.default_rng(seed)
    theta = ref_logits.copy()
    Vtab = np.zeros((T, T))                          # critic V[t, a's so far]
    hist, clipfrac = [], []
    for it in range(iters):
        # (1) rollouts from the current policy
        S, Aact, LPold = np.zeros((batch, T), int), np.zeros((batch, T), int), np.zeros((batch, T))
        NA = np.zeros((batch, T), int)                 # a's written before step t (critic input)
        R = np.zeros((batch, T))
        for b in range(batch):
            y = ()
            for t in range(T):
                s = t; p = softmax(theta[s]); a = rng.choice(VOC, p=p)
                S[b, t], Aact[b, t], LPold[b, t] = s, a, math.log(p[a])
                NA[b, t] = y.count(0) if critic_sees_count else 0
                # (2) KL-shaped per-token reward, (3) RM score added at the last token
                R[b, t] = -beta * (math.log(p[a]) - math.log(ref_p[a]))
                y = y + (a,)
            R[b, -1] += rm(y)
        # (4) GAE with the critic, gamma = 1, lambda = 0.95
        ADV, RET = np.zeros((batch, T)), np.zeros((batch, T))
        for b in range(batch):
            vals = np.append(Vtab[np.arange(T), NA[b]], 0.0)
            _, adv = gae(R[b], vals)
            ADV[b], RET[b] = adv, adv + vals[:-1]
        # (5) several epochs of clipped minibatch updates on this one batch
        nclip = 0
        for ep in range(epochs):
            order = rng.permutation(batch)
            for start in range(0, batch, mb):
                idx = order[start:start + mb]
                gth = np.zeros_like(theta)
                for b in idx:
                    for t in range(T):
                        s, a, A_ = S[b, t], Aact[b, t], ADV[b, t]
                        p = softmax(theta[s]); ratio = math.exp(math.log(p[a]) - LPold[b, t])
                        clipped = (A_ > 0 and ratio > 1 + eps) or (A_ < 0 and ratio < 1 - eps)
                        nclip += clipped
                        if not clipped:                  # gradient of ratio * A is ratio * A * (onehot - p)
                            e = -p.copy(); e[a] += 1
                            gth[s] += ratio * A_ * e
                        Vtab[t, NA[b, t]] += vlr * (RET[b, t] - Vtab[t, NA[b, t]]) / len(idx)
                theta += lr * gth / (len(idx) * T)
        er, kl = seq_stats(theta)
        hist.append((er, kl, float(np.mean([softmax(th)[0] for th in theta]))))
        clipfrac.append(nclip / (epochs * batch * T))
    return np.array(hist), np.array(clipfrac)


h1, cf1 = ppo_rlhf(beta=0.1)
h0, cf0 = ppo_rlhf(beta=0.0)
hb, _ = ppo_rlhf(beta=0.1, critic_sees_count=False)   # a critic blind to the prefix
pstar = ref_p[0] * math.exp((1 / 3) / 0.1) / (ref_p[0] * math.exp((1 / 3) / 0.1) + ref_p[1] + ref_p[2])
pst = np.array([pstar, *(ref_p[1:] * (1 - pstar) / ref_p[1:].sum())])
N["toy_ref_p"] = ref_p.tolist()
N["toy_start_reward_kl"] = [r4(v) for v in seq_stats(ref_logits)]
N["toy_beta0.1_final_reward_kl_pa"] = [r4(v) for v in h1[-1]]
N["toy_beta0.1_iter25_reward_kl_pa"] = [r4(v) for v in h1[24]]
N["toy_beta0_final_reward_kl_pa"] = [r4(v) for v in h0[-1]]
N["toy_closed_form_pa_beta0.1"] = r4(pstar)
N["toy_closed_form_kl_beta0.1"] = r4(3 * (pst * np.log(pst / ref_p)).sum())
N["toy_clipfrac_iters1to5_beta0.1"] = [r4(v) for v in cf1[:5]]
N["toy_clipfrac_mean_beta0.1"] = r4(cf1.mean())
N["toy_blind_critic_final_reward_kl_pa"] = [r4(v) for v in hb[-1]]
N["toy_iters_batch_epochs_mb"] = [150, 64, 4, 16]

# --------------------------------------------------------------------------
# 6. Four models in memory: a 7B example (3.6), and the dataflow diagram (3.1)
# --------------------------------------------------------------------------
P = 7e9
train_b, frozen_b = 16, 2       # bf16 weights 2 + bf16 grads 2 + fp32 master 4 + Adam m 4 + v 4; frozen bf16 2
mem = {"policy": P * train_b / 1e9, "critic": P * train_b / 1e9,
       "reference": P * frozen_b / 1e9, "reward model": P * frozen_b / 1e9}
N["mem_per_model_GB"] = {k: round(v) for k, v in mem.items()}
N["mem_ppo_total_GB"] = round(sum(mem.values()))
N["mem_grpo_beta0_GB"] = round(P * train_b / 1e9)
N["mem_grpo_kl_GB"] = round(P * (train_b + frozen_b) / 1e9)
N["mem_dpo_GB"] = round(P * (train_b + frozen_b) / 1e9)
N["mem_80GB_gpus_ppo"] = math.ceil(N["mem_ppo_total_GB"] / 80)

fig, ax = new_fig(h=3.9)
names = ["PPO-RLHF", "GRPO, β > 0", "GRPO, β = 0"]
stacks = [[112, 112, 14, 14], [112, 0, 14, 0], [112, 0, 0, 0]]
labels = ["Policy (trained)", "Critic (trained)", "Reference (frozen)", "Reward model (frozen)"]
cols = [BLUE, ORANGE, GREY, GREEN]
left = np.zeros(3)
for j in range(4):
    vals = np.array([s[j] for s in stacks], float)
    ax.barh(names, vals, left=left, color=cols[j], label=labels[j])
    left += vals
for i, tot in enumerate(left):
    ax.text(tot + 3, i, f"{tot:.0f} GB", va="center", fontsize=10, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 300)
ax.set_xlabel("GB for weights, gradients and Adam state, before activations")
ax.legend(loc="lower right", fontsize=8.5)
finish(fig, ax, title="PPO-RLHF holds two trained 7B models and two frozen ones",
       subtitle="7B parameters; 16 bytes per trained parameter, 2 per frozen one",
       path=IMAGES / "ch03_fig_03.png")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(6.9, 4.2))
ax.set_xlim(0, 10); ax.set_ylim(0.6, 6.2); ax.axis("off"); ax.grid(False)
boxes = [
    (0.2, 4.2, "Prompts x", "from the RL prompt set", GREY),
    (3.4, 4.2, "Policy π_θ", "trained; writes y", BLUE),
    (6.9, 4.2, "Reward model r_φ", "frozen; scores y", GREEN),
    (3.4, 1.0, "Reference π_ref", "frozen SFT copy", GREY),
    (6.9, 1.0, "Critic V", "trained; value per token", ORANGE),
]
for x0, y0, head, sub, c in boxes:
    ax.add_patch(FancyBboxPatch((x0, y0), 2.5, 1.3, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=c, lw=2))
    ax.text(x0 + 1.25, y0 + 0.85, head, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(x0 + 1.25, y0 + 0.35, sub, ha="center", va="center", fontsize=8.5, color=GREY)
arrow = dict(arrowstyle="-|>", color=GREY, lw=1.4)
ax.annotate("", xy=(3.4, 4.85), xytext=(2.7, 4.85), arrowprops=arrow)            # prompts -> policy
ax.annotate("", xy=(6.9, 4.85), xytext=(5.9, 4.85), arrowprops=arrow)            # policy -> RM
ax.text(6.4, 5.0, "y", ha="center", fontsize=9, color=GREY)
ax.annotate("", xy=(4.0, 2.3), xytext=(4.0, 4.2), arrowprops=arrow)              # policy -> reference
ax.text(3.85, 3.25, "y", ha="right", fontsize=9, color=GREY)
ax.annotate("", xy=(8.9, 2.3), xytext=(8.9, 4.2), arrowprops=arrow)              # RM -> critic
ax.text(9.05, 3.25, "r at the\nlast token", ha="left", va="center", fontsize=8.5, color=GREY)
ax.annotate("", xy=(6.9, 1.65), xytext=(5.9, 1.65), arrowprops=arrow)            # reference -> critic
ax.text(6.4, 1.85, "KL per\ntoken", ha="center", va="bottom", fontsize=8.5, color=GREY)
ax.annotate("", xy=(5.4, 4.2), xytext=(7.3, 2.3),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4))            # critic -> policy
ax.text(6.55, 3.35, "GAE advantages,\nclipped update", ha="left", va="center", fontsize=8.5, color=ORANGE)
finish(fig, ax, title="PPO-RLHF runs four models for every batch",
       subtitle="Two are trained (policy, critic); two are frozen (reference, reward model)",
       path=IMAGES / "ch03_fig_01.png")

N["runtime_seconds"] = round(time.time() - T0)
import resource  # noqa: E402
N["peak_memory_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
N.save()
