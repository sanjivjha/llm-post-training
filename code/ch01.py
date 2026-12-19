"""Chapter 1. A language model is a policy.

Every number printed in drafts/04_ch01.md comes from this script.
Run: python code/ch01.py   (CPU, about 1 minute after the model is cached)
Writes images/ch01_fig_01..04.png and code/out/ch01_numbers.json.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import (IMAGES, Numbers, chat_ids, group_advantages, load_small_model,  # noqa: E402
                 next_token_dist, reinforce_grad, softmax, token_logprobs)
from bookstyle import (BLUE, GREEN, GREY, INK, LIGHT, ORANGE, apply, finish,  # noqa: E402
                       new_fig)

N = Numbers("ch01")
apply()
rng = np.random.default_rng(2026)

# --------------------------------------------------------------------------
# 1. A real policy: Qwen2.5-0.5B-Instruct (hook, sections 1.1 and 1.2)
# --------------------------------------------------------------------------
import re  # noqa: E402

import torch  # noqa: E402

tok, model = load_small_model()
N["model_params"] = int(sum(p.numel() for p in model.parameters()))
N["model_layers"] = model.config.num_hidden_layers
N["model_hidden"] = model.config.hidden_size
N["vocab_tokens"] = len(tok)                     # actions available at every step
N["vocab_rows"] = model.config.vocab_size        # embedding rows (padded)
N["log10_responses_20_tokens"] = round(20 * math.log10(len(tok)), 1)

QUESTION = ("A grid battery stores 6 MWh and discharges at a steady 1.5 MW. "
            "How many hours does a full discharge take? "
            "Reply in one sentence that ends with 'Answer: <number>'.")
N["question"] = QUESTION
prompt_ids = chat_ids(tok, QUESTION)
n_prompt = prompt_ids.shape[1]
N["prompt_tokens"] = int(n_prompt)
ones = torch.ones_like(prompt_ids)


def reward(text):
    """The chapter's reward function: 1 if the last 'Answer: <number>' equals 4, else 0."""
    m = re.findall(r"Answer:\s*(-?\d+(?:\.\d+)?)", text)
    return 1.0 if m and abs(float(m[-1]) - 4.0) < 1e-9 else 0.0


def greedy(max_new=40):
    out = model.generate(input_ids=prompt_ids, attention_mask=ones, do_sample=False,
                         max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
                         temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
    return tok.decode(out[0, n_prompt:], skip_special_tokens=True)


N["greedy_answer"] = greedy()
N["greedy_reward"] = reward(N["greedy_answer"])

# 32 rollouts at temperature 1 with no top-k or top-p: samples from the policy itself.
K, MAX_NEW = 32, 40
torch.manual_seed(0)
out = model.generate(input_ids=prompt_ids.repeat(K, 1), attention_mask=ones.repeat(K, 1),
                     do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                     repetition_penalty=1.0, max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id)
texts = [tok.decode(o[n_prompt:], skip_special_tokens=True) for o in out]
rs = [reward(t) for t in texts]
has_answer = [bool(re.search(r"Answer:\s*-?\d", t)) for t in texts]
says6 = [bool(re.search(r"Answer:\s*6\b", t)) for t in texts]
N["rollouts"] = K
N["rollout_max_new_tokens"] = MAX_NEW
N["rollouts_correct"] = int(sum(rs))
N["rollouts_numeric_answer"] = int(sum(has_answer))
N["rollouts_answer_6"] = int(sum(says6))
N["rollouts_no_numeric_answer"] = int(K - sum(has_answer))
N["rollout_examples"] = [t[:80] for t in texts[:6]]
# Exclusive outcome categories by the LAST "Answer: <number>" in each rollout.
last = [re.findall(r"Answer:\s*(-?\d+(?:\.\d+)?)", t) for t in texts]
cat = ["none" if not m else ("4" if float(m[-1]) == 4 else ("6" if float(m[-1]) == 6 else "other"))
       for m in last]
N["rollout_categories"] = {c: cat.count(c) for c in ("4", "6", "other", "none")}
# Rollouts that say "4 hours" in words but earn 0 (reward-function accident, section 1.2)
N["rollouts_say_4_hours_reward0"] = [t[:60] for t, r_ in zip(texts, rs)
                                     if r_ == 0 and re.search(r"\b4 hours", t)]

# The policy at one state: the model has written "A full discharge takes ".
STATE_TEXT = "A full discharge takes "
prefix = tok(STATE_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"]
N["state_text"] = STATE_TEXT
N["state_prefix_tokens"] = [tok.decode([int(i)]) for i in prefix[0]]
p = next_token_dist(model, torch.cat([prompt_ids, prefix], dim=1))
top = np.argsort(-p)[:10]
top_tokens = [tok.decode([int(i)]) for i in top]
N["state_top10_tokens"] = top_tokens
N["state_top10_probs"] = [round(float(p[i]), 3) for i in top]
N["p_token_4"] = round(float(p[tok("4", add_special_tokens=False)["input_ids"][0]]), 3)
N["p_not_4"] = round(1 - N["p_token_4"], 3)
nz = p[p > 0]
N["state_entropy_nats"] = round(float(-(nz * np.log(nz)).sum()), 3)

fig, ax = new_fig(h=4.2)
labels = [repr(t)[1:-1] for t in top_tokens]
cols = [ORANGE if t == "4" else BLUE for t in top_tokens]
ax.barh(range(10)[::-1], [p[i] for i in top], color=cols)
ax.set_yticks(range(10)[::-1], labels)
ax.set_xlabel("Probability of the next token")
ax.set_xlim(0, 0.82)
for k, i in enumerate(top):
    ax.text(p[i] + 0.008, 9 - k, f"{p[i]:.3f}", va="center", fontsize=9, color=INK)
finish(fig, ax, title="At one state the policy is a probability for every token",
       subtitle="Qwen2.5-0.5B-Instruct after 'A full discharge takes '; top 10 of 151,665 tokens",
       path=IMAGES / "ch01_fig_01.png")

# --------------------------------------------------------------------------
# 2. Response probability = product of token probabilities; one real update
# --------------------------------------------------------------------------
resp = {"six": "Answer: 6 hours.<|im_end|>", "four": "Answer: 4 hours.<|im_end|>"}
rid = {k: tok(v, add_special_tokens=False, return_tensors="pt")["input_ids"] for k, v in resp.items()}
for k in rid:
    lp = token_logprobs(model, prompt_ids, rid[k])
    N[f"{k}_tokens"] = [tok.decode([int(i)]) for i in rid[k][0]]
    N[f"{k}_token_logprobs"] = [round(float(v), 3) for v in lp]
    N[f"{k}_token_probs"] = [round(float(math.exp(v)), 3) for v in lp]
    N[f"{k}_logprob"] = round(float(lp.sum()), 3)
    N[f"{k}_prob"] = round(float(math.exp(lp.sum())), 4)
N["ratio_six_over_four"] = round(N["six_prob"] / N["four_prob"], 1)


def seq_logprob(r):
    ids = torch.cat([prompt_ids, r], dim=1)
    lp = torch.log_softmax(model(ids).logits[0, :-1].float(), dim=-1)
    return lp[n_prompt - 1:].gather(1, ids[0, n_prompt:, None]).sum()


# Policy-gradient loss for a batch of two: reward 1 for "four", 0 for "six",
# baseline 0.5, so advantages +0.5 and -0.5. Loss = -(sum of A * log pi(y|x)) / 2.
model.zero_grad()
loss = -(0.5 * seq_logprob(rid["four"]) + (-0.5) * seq_logprob(rid["six"])) / 2
loss.backward()
params = [q for q in model.parameters() if q.grad is not None]
N["real_pg_loss"] = round(float(loss.detach()), 4)
N["real_grad_norm"] = round(float(torch.sqrt(sum((q.grad ** 2).sum() for q in params))), 1)
for lr in (1e-5, 1e-4):
    with torch.no_grad():
        for q in params:
            q -= lr * q.grad
        a, b6 = float(seq_logprob(rid["four"])), float(seq_logprob(rid["six"]))
    tag = f"lr{lr:.0e}"
    N[f"{tag}_four_logprob"] = round(a, 3)
    N[f"{tag}_six_logprob"] = round(b6, 3)
    N[f"{tag}_four_prob"] = float(f"{math.exp(a):.3g}")
    N[f"{tag}_six_prob"] = float(f"{math.exp(b6):.3g}")
    N[f"{tag}_ratio_four_over_six"] = round(math.exp(a - b6), 1)
    N[f"{tag}_four_gain"] = round(math.exp(a) / N["four_prob"], 1)
    if lr == 1e-5:
        N[f"{tag}_greedy_answer"] = greedy()
    with torch.no_grad():
        for q in params:
            q += lr * q.grad

# --------------------------------------------------------------------------
# 3. The hand-checkable policy-gradient step (sections 1.4 and 1.5)
# --------------------------------------------------------------------------
# One question, three candidate answers, a softmax policy over them.
answers = ["4 hours", "9 hours", "0.25 hours"]
z0 = np.zeros(3)
p0 = softmax(z0)
actions = [0, 1, 0, 2]                 # four sampled answers (fixed for the hand example)
rewards = [1.0 if a == 0 else 0.0 for a in actions]
b = float(np.mean(rewards))
g, adv = reinforce_grad(p0, actions, rewards, baseline=b)
eta = 2.0
z1 = z0 + eta * g
p1 = softmax(z1)
N["pg_p0"] = [round(float(v), 4) for v in p0]
N["pg_rewards"] = rewards
N["pg_baseline"] = b
N["pg_advantages"] = adv.tolist()
N["pg_grad"] = [round(float(v), 4) for v in g]
N["pg_eta"] = eta
N["pg_z1"] = [round(float(v), 4) for v in z1]
N["pg_exp_z1"] = [round(float(v), 4) for v in np.exp(z1)]
N["pg_p1"] = [round(float(v), 4) for v in p1]
N["pg_expected_reward_before"] = round(float(p0[0]), 4)
N["pg_expected_reward_after"] = round(float(p1[0]), 4)
# Same batch with no baseline (advantage = reward)
g_nb, _ = reinforce_grad(p0, actions, rewards, baseline=0.0)
N["pg_grad_no_baseline"] = [round(float(v), 4) for v in g_nb]
# A batch where every answer is right: the baseline makes the update zero.
g_all, adv_all = reinforce_grad(p0, [0, 0, 0, 0], [1, 1, 1, 1], baseline=1.0)
g_all_nb, _ = reinforce_grad(p0, [0, 0, 0, 0], [1, 1, 1, 1], baseline=0.0)
N["pg_allright_grad_baseline"] = [round(float(v), 4) for v in g_all]
N["pg_allright_grad_no_baseline"] = [round(float(v), 4) for v in g_all_nb]
# Link to Chapter 5's definition: advantages of this group, population std.
N["pg_group_adv_population_std"] = [round(float(v), 4) for v in group_advantages(rewards, "population")]

fig, ax = new_fig(h=4.0)
x = np.arange(3)
ax.bar(x - 0.2, p0, 0.4, color=LIGHT, label="Before the step")
ax.bar(x + 0.2, p1, 0.4, color=[ORANGE, BLUE, BLUE], label="After one step")
for i in range(3):
    ax.text(i - 0.2, p0[i] + 0.01, f"{p0[i]:.3f}", ha="center", fontsize=10)
    ax.text(i + 0.2, p1[i] + 0.01, f"{p1[i]:.3f}", ha="center", fontsize=10)
ax.set_xticks(x, answers)
ax.set_ylabel("Probability")
ax.set_ylim(0, 0.62)
ax.legend(loc="upper right")
finish(fig, ax, title="One policy-gradient step moves probability to the rewarded answer",
       subtitle="Toy policy, 4 sampled answers, rewards 1, 0, 1, 0, baseline 0.5, step size 2",
       path=IMAGES / "ch01_fig_02.png")

# --------------------------------------------------------------------------
# 4. Why the baseline matters: variance over many batches (section 1.5)
# --------------------------------------------------------------------------
# Policy that is already right 70% of the time. Reward = format (1, every answer)
# + accuracy (1 for answer 0), the shape of DeepSeek-R1-Zero's rule reward (FACTS F-25).
pv = np.array([0.7, 0.2, 0.1])
G = 4
TRIALS = 20000
est_nb, est_b = [], []
for _ in range(TRIALS):
    acts = rng.choice(3, size=G, p=pv)
    rw = 1.0 + (acts == 0)
    est_nb.append(reinforce_grad(pv, acts, rw, 0.0)[0][0])
    est_b.append(reinforce_grad(pv, acts, rw, rw.mean())[0][0])
est_nb, est_b = np.array(est_nb), np.array(est_b)
true_grad = pv[0] * (1 - pv[0])        # d E[r] / d z_0 for a softmax policy
N["var_policy"] = pv.tolist()
N["var_G"] = G
N["var_trials"] = TRIALS
N["var_true_grad_z0"] = round(float(true_grad), 4)
N["var_mean_no_baseline"] = round(float(est_nb.mean()), 4)
N["var_mean_batch_mean_baseline"] = round(float(est_b.mean()), 4)
N["var_expected_batch_mean_baseline"] = round(float(true_grad * (G - 1) / G), 4)
N["var_std_no_baseline"] = round(float(est_nb.std()), 4)
N["var_std_batch_mean_baseline"] = round(float(est_b.std()), 4)
N["var_std_ratio"] = round(float(est_nb.std() / est_b.std()), 2)
# Leave-one-out baseline (unbiased) for the Watch out
est_loo = []
for _ in range(TRIALS):
    acts = rng.choice(3, size=G, p=pv)
    rw = 1.0 + (acts == 0)
    loo = (rw.sum() - rw) / (G - 1)
    gsum = np.zeros(3)
    for a, A in zip(acts, rw - loo):
        e = -pv.copy(); e[a] += 1
        gsum += A * e
    est_loo.append(gsum[0] / G)
est_loo = np.array(est_loo)
N["var_mean_loo_baseline"] = round(float(est_loo.mean()), 4)
N["var_std_loo_baseline"] = round(float(est_loo.std()), 4)

fig, ax = new_fig(h=4.0)
for est, off, col, lab in ((est_nb, -0.012, LIGHT, "No baseline"), (est_b, 0.012, BLUE, "Batch-mean baseline")):
    vals, cnt = np.unique(np.round(est, 4), return_counts=True)
    ax.bar(vals + off, cnt, width=0.022, color=col, label=f"{lab} (std {est.std():.3f})")
ax.axvline(true_grad, color=ORANGE, lw=2, label=f"True gradient {true_grad:.2f}")
ax.set_xlabel("Estimated gradient for the right answer's logit, one batch of 4")
ax.set_ylabel("Batches")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, title="A baseline cuts the noise of each gradient estimate",
       subtitle=f"Toy policy right 70% of the time, reward = format 1 + accuracy 1, {TRIALS:,} batches of {G}",
       path=IMAGES / "ch01_fig_03.png")

# --------------------------------------------------------------------------
# 5. The 2026 post-training pipeline (section 1.6), a diagram
# --------------------------------------------------------------------------
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(6.9, 4.2))
ax.set_xlim(0, 10); ax.set_ylim(1.1, 6.0); ax.axis("off"); ax.grid(False)
boxes = [
    (0.2, 4.3, "Pretrained\nbase model", "next-token loss\non web text", GREY),
    (2.7, 4.3, "Supervised\nfine-tuning", "copy written\nanswers (Ch 1)", BLUE),
    (5.2, 4.3, "Preference\ntuning", "DPO, or reward\nmodel + PPO (Ch 2-4)", BLUE),
    (7.7, 4.3, "RL with\nchecked rewards", "GRPO family,\nRLVR (Ch 5, 7)", ORANGE),
    (1.45, 1.4, "Domain experts", "SFT + RL each: math,\ncode, agents, chat", ORANGE),
    (4.45, 1.4, "On-policy\ndistillation", "one student learns\nfrom all (Ch 6)", GREEN),
    (7.45, 1.4, "Shipped model", "thinking on or off,\neffort levels (Ch 6)", GREY),
]
for x0, y0, head, sub, c in boxes:
    ax.add_patch(FancyBboxPatch((x0, y0), 2.1, 1.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=c, lw=2))
    ax.text(x0 + 1.05, y0 + 1.08, head, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(x0 + 1.05, y0 + 0.38, sub, ha="center", va="center", fontsize=8.5, color=GREY)
arrow = dict(arrowstyle="-|>", color=GREY, lw=1.4)
for x0 in (2.3, 4.8, 7.3):
    ax.annotate("", xy=(x0 + 0.4, 5.05), xytext=(x0, 5.05), arrowprops=arrow)
for x0 in (3.55, 6.55):
    ax.annotate("", xy=(x0 + 0.9, 2.15), xytext=(x0, 2.15), arrowprops=arrow)
ax.annotate("", xy=(2.5, 2.9), xytext=(8.75, 4.3),
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2, connectionstyle="arc3,rad=-0.12"))
finish(fig, ax, title="Post-training: imitate, prefer, verify, then consolidate",
       subtitle="Top row: Tülu 3 (2024). Bottom row: DeepSeek V4, Nemotron 3 Ultra (2026)",
       path=IMAGES / "ch01_fig_04.png")

N.save()
