"""Chapter 4. Preference optimization without a reward model.

Every number printed in drafts/07_ch04.md comes from this script.
Run: python code/ch04.py   (CPU, about 2 to 3 minutes on an idle 2-core machine, peak about 4 GB of memory, after the model and data are cached)
Writes images/ch04_fig_01..03.png (02 = real DPO steps, 03 = DPO vs IPO) and code/out/ch04_numbers.json.
Data: HuggingFaceH4/ultrafeedback_binarized (MIT, revision 3949bf5, test_prefs, FACTS F-124).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES, Numbers, chat_ids, load_small_model  # noqa: E402
from bookstyle import BLUE, GREEN, GREY, INK, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402

N = Numbers("ch04")
apply()
T0 = time.time()
r4 = lambda v: round(float(v), 4)  # noqa: E731
sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731

# --------------------------------------------------------------------------
# 1. The closed-form optimum of the KL objective, checked on three answers (4.1)
# --------------------------------------------------------------------------
ref = np.array([0.5, 0.3, 0.2])        # reference policy over three answers (teaching values)
rew = np.array([1.0, 0.0, 0.5])        # reward of each answer
b = 0.5                                # KL weight beta
Z = float((ref * np.exp(rew / b)).sum())
pstar = ref * np.exp(rew / b) / Z
obj = lambda p: float(p @ rew - b * (p * np.log(p / ref)).sum())  # noqa: E731
N["cf_Z"] = r4(Z)
N["cf_pstar"] = [r4(v) for v in pstar]
N["cf_objective_at_pstar"] = r4(obj(pstar))
N["cf_objective_at_ref"] = r4(obj(ref))
rng = np.random.default_rng(4)
best_random = max(obj(q) for q in rng.dirichlet(np.ones(3), 20000))
N["cf_best_of_20000_random_policies"] = r4(best_random)
N["cf_log_Z_times_beta"] = r4(b * math.log(Z))
N["cf_recovered_reward"] = [r4(b * math.log(pstar[i] / ref[i]) + b * math.log(Z)) for i in range(3)]
N["cf_reward_gap_0_minus_2_from_ratios"] = r4(b * math.log(pstar[0] / ref[0]) - b * math.log(pstar[2] / ref[2]))

# --------------------------------------------------------------------------
# 2. DPO by hand (4.2)
# --------------------------------------------------------------------------
beta = 0.1
pc, rc, pr, rr = -12.0, -12.5, -15.0, -14.0     # log pi(y_w), log ref(y_w), log pi(y_l), log ref(y_l)
m = beta * ((pc - rc) - (pr - rr))
N["dpo_implicit_rewards"] = [r4(beta * (pc - rc)), r4(beta * (pr - rr))]
N["dpo_margin"] = r4(m)
N["dpo_loss"] = r4(-math.log(sig(m)))
N["dpo_grad_weight"] = r4(sig(-m))
N["dpo_effective_advantage"] = r4(beta * sig(-m))     # the +/- weight on grad log pi(y_w), grad log pi(y_l)
N["dpo_loss_at_init"] = r4(math.log(2))
N["dpo_loss_margin_1_2_5"] = [r4(-math.log(sig(v))) for v in (1, 2, 5)]

fig, ax = new_fig(h=4.0)
mm = np.linspace(-4, 6, 300)
ax.plot(mm, -np.log(sig(mm)), color=BLUE, label="DPO loss −log σ(margin)")
ax.plot(mm, sig(-mm), color=ORANGE, label="Gradient weight σ(−margin)")
ax.scatter([0, m], [math.log(2), -math.log(sig(m))], color=INK, zorder=5)
ax.annotate("start: policy = reference\nloss ln 2 = 0.6931", (0, math.log(2)), xytext=(-3.8, 2.4),
            fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
ax.annotate(f"worked pair: margin {m:.2f}\nloss {-math.log(sig(m)):.4f}", (m, -math.log(sig(m))),
            xytext=(1.6, 1.4), fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
ax.set_xlabel("Margin β[(log π − log π_ref)(y_w) − (log π − log π_ref)(y_l)]")
ax.set_ylabel("Loss, weight")
ax.legend(loc="upper right", fontsize=9)
finish(fig, ax, title="DPO is logistic regression on the implicit reward margin",
       subtitle="Loss and per-pair gradient weight against the margin; β = 0.1 in the worked pair",
       path=IMAGES / "ch04_fig_01.png")

# --------------------------------------------------------------------------
# 3. Variants on the same pair: IPO, SimPO, KTO, ORPO (4.3)
# --------------------------------------------------------------------------
h = (pc - rc) - (pr - rr)
tau = 0.1
N["ipo_h"] = r4(h)
N["ipo_target"] = r4(1 / (2 * tau))
N["ipo_loss"] = r4((h - 1 / (2 * tau)) ** 2)
Lw, Ll, bs, gs = 20, 25, 2.0, 1.0
N["simpo_lengths"] = [Lw, Ll]
N["simpo_avg_logp"] = [r4(pc / Lw), r4(pr / Ll)]
N["simpo_loss"] = r4(-math.log(sig(bs * (pc / Lw - pr / Ll) - gs)))
N["simpo_loss_if_no_gamma"] = r4(-math.log(sig(bs * (pc / Lw - pr / Ll))))
z0 = 0.0
N["kto_desirable_loss"] = r4(1 - sig(beta * (pc - rc) - z0))
N["kto_undesirable_loss"] = r4(1 - sig(z0 - beta * (pr - rr)))
# Online DPO bookkeeping (teaching values): prompts per iteration -> generations and judge calls
P_ONLINE = 1000
N["online_generations_judge_calls_both_orders"] = [2 * P_ONLINE, 2 * P_ONLINE]
pw_avg, pl_avg = math.exp(pc / Lw), math.exp(pr / Ll)
odds = lambda p: p / (1 - p)  # noqa: E731
N["orpo_avg_probs"] = [r4(pw_avg), r4(pl_avg)]
N["orpo_odds_term"] = r4(-math.log(sig(math.log(odds(pw_avg)) - math.log(odds(pl_avg)))))
N["orpo_sft_term"] = r4(-pc / Lw)

fig, axes = new_fig(1, 2, h=3.8)
hh = np.linspace(-2, 10, 300)
axes[0].plot(hh, -np.log(sig(beta * hh)), color=BLUE)
axes[0].scatter([h], [-math.log(sig(beta * h))], color=INK, zorder=5)
axes[0].set_title("DPO, β = 0.1: keeps falling", fontsize=11)
axes[0].set_xlabel("Log-ratio margin h")
axes[0].set_ylabel("Loss")
axes[1].plot(hh, (hh - 1 / (2 * tau)) ** 2, color=ORANGE)
axes[1].scatter([h], [(h - 1 / (2 * tau)) ** 2], color=INK, zorder=5)
axes[1].axvline(1 / (2 * tau), color=GREY, lw=1, ls="--")
axes[1].set_title("IPO, τ = 0.1: minimum at h = 5", fontsize=11)
axes[1].set_xlabel("Log-ratio margin h")
finish(fig, axes[0], title="IPO stops pushing once the margin reaches its target",
       subtitle="Loss against the log-ratio margin h; the dot is the worked pair, h = 1.5",
       path=IMAGES / "ch04_fig_03.png")

# --------------------------------------------------------------------------
# 4. DPO on real pairs with Qwen2.5-0.5B-Instruct (hook, 4.2, Watch out in 4.5)
# --------------------------------------------------------------------------
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402

tok, model = load_small_model()
uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs",
                  revision="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85")
ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
cand = [i for i in range(len(uf))
        if len(uf[i]["prompt"]) <= 200 and uf[i]["score_chosen"] - uf[i]["score_rejected"] >= 2
        and ntok(uf[i]["chosen"][-1]["content"]) <= 40 and ntok(uf[i]["rejected"][-1]["content"]) <= 40]
TRAIN, HELD = cand[:4], cand[4:8]
N["real_pairs_train_heldout"] = [len(TRAIN), len(HELD)]
N["real_train_prompts"] = [uf[i]["prompt"][:70] for i in TRAIN]


def encode(i):
    x = uf[i]
    p = chat_ids(tok, x["prompt"])
    out = []
    for key in ("chosen", "rejected"):
        y = tok(x[key][-1]["content"] + "<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"]
        out.append((p, y))
    return out


data = {i: encode(i) for i in TRAIN + HELD}
N["real_response_tokens_train"] = [[int(y.shape[1]) for _, y in data[i]] for i in TRAIN]


def seq_logp(p, y, grad=False):
    """Summed log pi(y | x); the output layer is computed only at the response positions."""
    ids = torch.cat([p, y], dim=1)
    with torch.set_grad_enabled(grad):
        logits = model(ids, logits_to_keep=y.shape[1] + 1).logits[0, :-1].float()
        return (logits.gather(1, y[0, :, None])[:, 0] - torch.logsumexp(logits, -1)).sum()


ref_lp = {i: [float(seq_logp(p, y)) for p, y in data[i]] for i in TRAIN + HELD}


def dpo_terms(i, grad=False):
    (pw, yw), (pl, yl) = data[i]
    lw, ll = seq_logp(pw, yw, grad), seq_logp(pl, yl, grad)
    margin = beta * ((lw - ref_lp[i][0]) - (ll - ref_lp[i][1]))
    return -torch.nn.functional.logsigmoid(margin), lw, ll, margin


held_init = [float(dpo_terms(i)[0]) for i in HELD]     # policy = reference here, so ln 2 expected
N["real_ref_logp_train"] = [[round(v, 2) for v in ref_lp[i]] for i in TRAIN]

LR, STEPS = 2e-5, 5
# Train the top 12 of the 24 transformer blocks and the final norm; freeze the rest, including the
# embedding matrix that the output layer shares. This keeps the run under about 4 GB of memory.
for q in model.parameters():
    q.requires_grad_(False)
for blk in model.model.layers[12:]:
    for q in blk.parameters():
        q.requires_grad_(True)
model.model.norm.weight.requires_grad_(True)
params = [q for q in model.parameters() if q.requires_grad]
N["real_trained_params"] = int(sum(q.numel() for q in params))
hist = []
for step in range(STEPS + 1):
    model.zero_grad()
    tot, lws, lls, step0_losses = 0.0, [], [], []
    for i in TRAIN:
        loss, lw, ll, _ = dpo_terms(i, grad=step < STEPS)
        step0_losses.append(loss.item())
        if step < STEPS:
            (loss / len(TRAIN)).backward()
        tot += loss.item() / len(TRAIN)
        lws.append(lw.item() - ref_lp[i][0]); lls.append(ll.item() - ref_lp[i][1])
    hist.append((step, tot, float(np.mean(lws)), float(np.mean(lls))))
    if step == 0:
        init_losses = step0_losses + held_init
    if step == STEPS:
        final_changes = list(zip(lws, lls))
    if step < STEPS:
        with torch.no_grad():
            for q in params:
                if q.grad is not None:
                    q -= LR * q.grad
hist = np.array(hist)
N["real_init_losses"] = [round(v, 4) for v in init_losses]
N["real_init_loss_max_abs_dev_from_ln2"] = float(f"{max(abs(v - math.log(2)) for v in init_losses):.1e}")
N["real_lr_steps"] = [LR, STEPS]
N["real_train_loss_by_step"] = [r4(v) for v in hist[:, 1]]
N["real_chosen_change_by_step"] = [round(float(v), 3) for v in hist[:, 2]]
N["real_rejected_change_by_step"] = [round(float(v), 3) for v in hist[:, 3]]
N["real_after_step1_loss"] = r4(hist[1, 1])
N["real_per_pair_chosen_rejected_change_final"] = [[round(a, 2), round(b_, 2)] for a, b_ in final_changes]
held_after = [float(dpo_terms(i)[0]) for i in HELD]
N["real_heldout_loss_after"] = r4(np.mean(held_after))
N["real_heldout_margin_positive_after"] = int(sum(v < math.log(2) for v in held_after))

fig, ax = new_fig(h=4.0)
ax.plot(hist[:, 0], hist[:, 2], color=BLUE, marker="o", label="Chosen: change in log π(y_w)")
ax.plot(hist[:, 0], hist[:, 3], color=ORANGE, marker="s", label="Rejected: change in log π(y_l)")
ax.plot(hist[:, 0], hist[:, 2] - hist[:, 3], color=GREY, ls="--", label="Gap (chosen − rejected)")
ax.axhline(0, color=LIGHT, lw=1)
ax.set_xlabel(f"DPO step (plain SGD, learning rate {LR:g}, 4 pairs)")
ax.set_ylabel("Change from the reference, nats")
ax.legend(loc="lower left", fontsize=9)
finish(fig, ax, title="Five DPO steps move chosen up and rejected down",
       subtitle="Qwen2.5-0.5B-Instruct, top 12 blocks trained, 4 UltraFeedback pairs, means",
       path=IMAGES / "ch04_fig_02.png")

N["runtime_seconds"] = round(time.time() - T0)
import resource  # noqa: E402
N["peak_memory_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
N.save()
