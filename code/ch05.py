"""Chapter 5. GRPO and verifiable rewards.

Every number printed in drafts/08_ch05.md comes from this script or from FACTS.md.
Run: python code/ch05.py   (CPU, under a minute; the GSM8K and tokenizer cells use the HF cache)
Writes images/ch05_fig_01..04.png and code/out/ch05_numbers.json.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES, Numbers, group_advantages, softmax  # noqa: E402
from bookstyle import BLUE, GREEN, GREY, INK, ORANGE, apply, finish, new_fig  # noqa: E402
from toy_grpo import make_task, run_grpo  # noqa: E402

N = Numbers("ch05")
apply()
r4 = lambda x: round(float(x), 4)  # noqa: E731

# --------------------------------------------------------------------------
# 1. Hook and the R1 recipe in numbers (FACTS F-22 to F-27)
# --------------------------------------------------------------------------
N["r1zero_gpu_hours_check"] = 64 * 8 * 198          # 64 nodes x 8 H800 x ~198 h
N["r1zero_gpuh_per_step"] = round(101_000 / 10_400, 2)
N["r1zero_responses_per_step"] = 32 * 16             # 32 questions x 16 samples
N["r1zero_aime_gain_points"] = round(77.9 - 15.6, 1)

# --------------------------------------------------------------------------
# 2. Group-relative advantages, with the std form named (section 5.1)
# --------------------------------------------------------------------------
for form, kw in [("population", {}), ("sample", {}), ("trl", {"eps": 1e-4})]:
    std = "sample" if form == "trl" else form
    N[f"adv_1001_{form}"] = [r4(v) for v in group_advantages([1, 0, 0, 1], std, **kw)]
g8 = [1, 1, 1, 0, 0, 0, 0, 0]
for form in ("population", "sample", "none"):
    a = group_advantages(g8, form)
    N[f"adv_g8_3right_{form}"] = [r4(a[0]), r4(a[3])]

# TRL's own code path: (r - mean) / (nanstd + 1e-4), nanstd = sample std (FACTS F-33)
import torch  # noqa: E402
from trl.trainer.utils import nanstd  # noqa: E402

rt = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
trl_adv = (rt - rt.mean(1, keepdim=True)) / (nanstd(rt, dim=1, keepdim=True) + 1e-4)
N["trl_nanstd_1001"] = r4(nanstd(rt, dim=1))
N["trl_adv_1001"] = [r4(v) for v in trl_adv[0]]

fig, ax = new_fig(h=4.2)
x = np.arange(3)
labels = ["Population std\n(divide by G)", "Sample std\n(divide by G - 1)", "No std scaling\n(Dr. GRPO)"]
right = [N["adv_g8_3right_population"][0], N["adv_g8_3right_sample"][0], N["adv_g8_3right_none"][0]]
wrong = [N["adv_g8_3right_population"][1], N["adv_g8_3right_sample"][1], N["adv_g8_3right_none"][1]]
ax.bar(x - 0.18, right, 0.36, color=ORANGE, label="each of the 3 right answers")
ax.bar(x + 0.18, wrong, 0.36, color=BLUE, label="each of the 5 wrong answers")
for i in range(3):
    ax.text(x[i] - 0.18, right[i] + 0.04, f"{right[i]:+.3f}", ha="center", fontsize=9, color=INK)
    ax.text(x[i] + 0.18, wrong[i] - 0.12, f"{wrong[i]:+.3f}", ha="center", fontsize=9, color=INK)
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xticks(x, labels)
ax.set_ylabel("Advantage")
ax.set_ylim(-1.0, 1.5)
ax.legend(loc="upper right", fontsize=9)
finish(fig, ax, title="The std form changes the size of every GRPO advantage",
       subtitle="One group of G = 8 answers, 3 right (reward 1) and 5 wrong (reward 0)",
       path=IMAGES / "ch05_fig_01.png")

# --------------------------------------------------------------------------
# 3. One GRPO update by hand (section 5.1)
# --------------------------------------------------------------------------
# Toy policy over three replies to the battery question: "4 hours" (right),
# "9 hours" (multiplied), "0.25 hours" (divided the wrong way). Teaching values.
p0 = np.array([0.2, 0.5, 0.3])
z0 = np.log(p0)
ks = [1, 0, 1, 2]                      # sampled: "9", "4", "9", "0.25"
rs = np.array([0.0, 1.0, 0.0, 0.0])
A = group_advantages(rs, "sample")     # sample std, no epsilon, to keep it hand-checkable
N["hand_rewards"] = rs.tolist()
N["hand_mean_sample_std"] = [r4(rs.mean()), r4(rs.std(ddof=1))]
N["hand_adv_sample"] = [r4(v) for v in A]
N["hand_adv_population"] = [r4(v) for v in group_advantages(rs, "population")]
grad = np.zeros(3)
for k, a in zip(ks, A):
    oh = -p0.copy()
    oh[k] += 1
    grad += a * oh
grad /= len(ks)
N["hand_grad"] = [r4(v) for v in grad]
p1 = softmax(z0 + 1.0 * grad)            # step size eta = 1
N["hand_exp_grad"] = [r4(v) for v in np.exp(grad)]
N["hand_p_times_exp_and_sum"] = [r4(v) for v in p0 * np.exp(grad)] + [r4((p0 * np.exp(grad)).sum())]
N["hand_p1"] = [r4(v) for v in p1]
N["hand_expected_reward_before_after"] = [r4(p0[0]), r4(p1[0])]
ratio = p1 / p0
N["hand_ratios"] = [r4(v) for v in ratio]
N["hand_clip_check"] = {"4 hours (A>0)": f"ratio {ratio[0]:.3f} > 1.2: clipped on a second pass",
                        "9 hours (A<0)": f"ratio {ratio[1]:.3f} >= 0.8: still active",
                        "0.25 hours (A<0)": f"ratio {ratio[2]:.3f} >= 0.8: still active"}
# A group of two: the sample std makes every advantage +-0.7071 whatever the gap
N["adv_G2_sample"] = [r4(v) for v in group_advantages([0.3, 0.9], "sample")]
# loss value at the start (ratio 1): -(1/G) sum A_i * ratio_i
N["hand_surrogate_start"] = r4(-(A * 1.0).mean())

# --------------------------------------------------------------------------
# 4. Zero-variance groups and dynamic sampling (section 5.2)
# --------------------------------------------------------------------------
zv = lambda p, G: p ** G + (1 - p) ** G  # noqa: E731
N["zero_var_prob"] = {f"p={p},G={G}": r4(zv(p, G)) for p, G in
                      [(0.5, 8), (0.9, 8), (0.95, 8), (0.9, 16), (0.125, 8)]}
# DAPO-style dynamic sampling: groups needed to fill a batch of 32 informative groups
N["groups_to_fill_32_at_p0.9_G8"] = round(32 / (1 - zv(0.9, 8)), 1)
ps = np.linspace(0, 1, 401)
fig, ax = new_fig(h=4.2)
for G, c in [(4, GREY), (8, BLUE), (16, ORANGE)]:
    ax.plot(ps, zv(ps, G), color=c, label=f"G = {G}")
ax.scatter([0.9], [zv(0.9, 8)], color=INK, zorder=5)
ax.annotate(f"p = 0.9, G = 8: {zv(0.9, 8):.3f}", (0.9, zv(0.9, 8)), (0.48, 0.62),
            arrowprops=dict(arrowstyle="->", color=GREY), fontsize=9)
ax.set_xlabel("Chance p that one answer to the prompt is right")
ax.set_ylabel("P(all G rewards equal)")
ax.legend(loc="upper center")
finish(fig, ax, title="Easy and impossible prompts give groups with no signal",
       subtitle="Probability that a group of G answers is all right or all wrong: p^G + (1 - p)^G",
       path=IMAGES / "ch05_fig_02.png")

# --------------------------------------------------------------------------
# 5. Token loss and loss aggregation (section 5.3)
# --------------------------------------------------------------------------
L1, L2, Lmax = 10, 100, 512
w = {"grpo": [1 / L1 / 2, -1 / L2 / 2], "dapo": [1 / (L1 + L2), -1 / (L1 + L2)],
     "dr_grpo": [1 / (2 * Lmax), -1 / (2 * Lmax)]}
N["tokweight_grpo"] = [r4(v) for v in w["grpo"]]
N["tokweight_dapo"] = [r4(v) for v in w["dapo"]]
N["tokweight_drgrpo"] = [round(v, 6) for v in w["dr_grpo"]]
N["seqshare_grpo"] = [0.5, 0.5]
N["seqshare_dapo"] = [r4(L1 / (L1 + L2)), r4(L2 / (L1 + L2))]
N["seqshare_drgrpo"] = [r4(L1 / (L1 + L2)), r4(L2 / (L1 + L2))]
N["grpo_short_over_long_per_token"] = round(abs(w["grpo"][0] / w["grpo"][1]), 1)

fig, ax = new_fig(h=4.2)
names = ["grpo\n(per-response mean)", "dapo\n(per-token mean, TRL default)", "dr_grpo\n(divide by G x 512)"]
vals_s = [abs(w[k][0]) for k in w]
vals_l = [abs(w[k][1]) for k in w]
xx = np.arange(3)
ax.bar(xx - 0.18, vals_s, 0.36, color=ORANGE, label="10-token answer, A = +1")
ax.bar(xx + 0.18, vals_l, 0.36, color=BLUE, label="100-token answer, A = -1")
ax.set_yscale("log")
for i in range(3):
    ax.text(xx[i] - 0.18, vals_s[i] * 1.15, f"{vals_s[i]:.4g}", ha="center", fontsize=8.5)
    ax.text(xx[i] + 0.18, vals_l[i] * 1.15, f"{vals_l[i]:.4g}", ha="center", fontsize=8.5)
ax.set_xticks(xx, names)
ax.set_ylabel("Size of the push on each token (log scale)")
ax.set_ylim(5e-4, 0.12)
ax.legend(loc="upper right", fontsize=9)
finish(fig, ax, title="'grpo' pushes each token of a long answer 10 times less",
       subtitle="Two answers, 10 and 100 tokens; weight each token receives under three aggregations",
       path=IMAGES / "ch05_fig_03.png")

# --------------------------------------------------------------------------
# 6. Clipping, clip-higher, GSPO and CISPO (section 5.4)
# --------------------------------------------------------------------------
N["clip_ratio1.25_eps0.2"] = r4(min(1.25, 1.2))
N["clip_ratio1.25_epshigh0.28"] = r4(min(1.25, 1.28))
# Why clip-higher: the cap is relative, so a rare token can grow only a little per update
N["max_new_prob_from_0.01_eps0.2_0.28"] = [r4(0.01 * 1.2), r4(0.01 * 1.28)]
N["max_new_prob_from_0.9_eps0.2"] = r4(min(0.9 * 1.2, 1.0))
tok_lr = np.array([0.10, -0.02, 0.05, 0.03])
N["gspo_token_ratios"] = [r4(v) for v in np.exp(tok_lr)]
N["gspo_seq_ratio"] = r4(math.exp(tok_lr.mean()))
N["gspo_in_range_3e-4_4e-4"] = bool(1 - 3e-4 <= math.exp(tok_lr.mean()) <= 1 + 4e-4)
N["cispo_weights"] = {str(r_): r4(min(r_, 5.0)) for r_ in (0.6, 1.6, 7.0)}

rr = np.linspace(0.0, 6.0, 601)
fig, ax = new_fig(h=4.2)
ax.plot(rr, np.where(rr <= 1.2, rr, 0), color=GREY, label="PPO / GRPO clip, eps = 0.2")
ax.plot(rr, np.where(rr <= 1.28, rr, 0), color=BLUE, ls="--", label="clip-higher, eps_high = 0.28")
ax.plot(rr, np.minimum(rr, 5.0), color=ORANGE, label="CISPO, weight min(ratio, 5)")
ax.set_xlabel("Importance ratio of a token whose advantage is positive")
ax.set_ylabel("Weight on its gradient")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, title="Clipping drops a token's gradient; CISPO only caps it",
       subtitle="Gradient weight vs ratio for A > 0; above the clip range PPO-style rules give 0",
       path=IMAGES / "ch05_fig_04.png")

# --------------------------------------------------------------------------
# 7. The optional KL term (section 5.5)
# --------------------------------------------------------------------------
lr_ = -0.2                                  # log(pi_ref / pi_theta) at one token
N["k3_token"] = r4(math.exp(lr_) - 1 - lr_)
N["beta_k3"] = round(0.001 * (math.exp(lr_) - 1 - lr_), 7)
N["mem_7b_grpo_beta0_GB"] = round(7e9 * 16 / 1e9)
N["mem_7b_grpo_kl_GB"] = round(7e9 * (16 + 2) / 1e9)

# --------------------------------------------------------------------------
# 8. GSM8K and the tokenizer: data for the laptop run and thinking tags
# --------------------------------------------------------------------------
from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from rrl import SMALL_MODEL, SMALL_MODEL_REV  # noqa: E402

gsm = load_dataset("openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866")
N["gsm8k_train_test"] = [len(gsm["train"]), len(gsm["test"])]
tok = AutoTokenizer.from_pretrained(SMALL_MODEL, revision=SMALL_MODEL_REV)
lens = np.array([len(tok(a, add_special_tokens=False)["input_ids"]) for a in gsm["train"]["answer"]])
N["gsm8k_ref_solution_tokens_mean_median_max"] = [round(float(lens.mean()), 1), int(np.median(lens)),
                                                  int(lens.max())]
N["gsm8k_ref_solution_share_le_256"] = r4((lens <= 256).mean())
N["think_tag_tokens_qwen2.5"] = [tok.decode([i]) for i in tok("<think>", add_special_tokens=False)["input_ids"]]
N["gsm8k_example_answer_line"] = gsm["train"][0]["answer"].split("\n")[-1]

# --------------------------------------------------------------------------
# 9. A GRPO loop on a toy policy (notebook; numbers quoted in section 5.8)
# --------------------------------------------------------------------------
logits, rewards, lengths = make_task(n_prompts=64, k=4, seed=0)
p_init = softmax(logits)
N["toy_prompts_candidates_G"] = [64, 4, 8]
N["toy_initial_accuracy"] = r4((p_init * rewards).sum(1).mean())
runs = {}
for form in ("sample", "none"):
    lg = run_grpo(logits, rewards, lengths, steps=150, G=8, lr=0.5 if form == "sample" else 1.0,
                  std=form, seed=1)
    runs[form] = lg
    N[f"toy_{form}_accuracy_step0_50_150"] = [r4(lg["accuracy"][s]) for s in (0, 50, 150)]
    N[f"toy_{form}_frac_zero_std_first10_last10"] = [r4(np.mean(lg["frac_reward_zero_std"][:10])),
                                                     r4(np.mean(lg["frac_reward_zero_std"][-11:-1]))]
N.save()
