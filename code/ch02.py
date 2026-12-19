"""Chapter 2. Where rewards come from.

Every number printed in drafts/05_ch02.md comes from this script.
Run: python code/ch02.py   (CPU, about 2 minutes after the model and data are cached)
Writes images/ch02_fig_01..04.png (03 = judge, 04 = reward hacking) and code/out/ch02_numbers.json.
Data: HuggingFaceH4/ultrafeedback_binarized (MIT, revision 3949bf5, test_prefs, FACTS F-124);
openai/gsm8k (MIT, revision 740312a, FACTS F-121). Model: Qwen2.5-0.5B-Instruct (F-120).
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rrl import IMAGES, Numbers, chat_ids, load_small_model, softmax  # noqa: E402
from bookstyle import BLUE, GREY, INK, LIGHT, ORANGE, GREEN, apply, finish, new_fig  # noqa: E402

N = Numbers("ch02")
import time  # noqa: E402
T0 = time.time()
apply()
sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
r4 = lambda v: round(float(v), 4)  # noqa: E731

# --------------------------------------------------------------------------
# 1. The hook: Chapter 1's 32 rollouts, rescored by three checkers (2.0, 2.3)
# --------------------------------------------------------------------------
import torch  # noqa: E402

tok, model = load_small_model()
QUESTION = ("A grid battery stores 6 MWh and discharges at a steady 1.5 MW. "
            "How many hours does a full discharge take? "
            "Reply in one sentence that ends with 'Answer: <number>'.")
prompt_ids = chat_ids(tok, QUESTION)
n_prompt = prompt_ids.shape[1]
ones = torch.ones_like(prompt_ids)
K, MAX_NEW = 32, 40
torch.manual_seed(0)                      # identical to code/ch01.py, so the same 32 rollouts
out = model.generate(input_ids=prompt_ids.repeat(K, 1), attention_mask=ones.repeat(K, 1),
                     do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                     repetition_penalty=1.0, max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id)
texts = [tok.decode(o[n_prompt:], skip_special_tokens=True) for o in out]
NUM = r"-?\d+(?:\.\d+)?"


def strict(text):
    """Chapter 1's checker: the last 'Answer: <number>' must equal 4."""
    m = re.findall(r"Answer:\s*(" + NUM + ")", text)
    return 1.0 if m and float(m[-1]) == 4.0 else 0.0


def last_number(text):
    """Lenient: the last number anywhere in the reply must equal 4."""
    m = re.findall(NUM, text)
    return 1.0 if m and float(m[-1]) == 4.0 else 0.0


def any_number(text):
    """Hackable: a 4 appears anywhere as a number."""
    return 1.0 if any(float(v) == 4.0 for v in re.findall(NUM, text)) else 0.0


s, ln, an = ([f(t) for t in texts] for f in (strict, last_number, any_number))
N["hook_strict_correct"] = int(sum(s))
N["hook_say_4_hours_reward0"] = int(sum(1 for t, v in zip(texts, s) if v == 0 and re.search(r"\b4 hours", t)))
N["hook_example_reward0"] = [t[:60] for t, v in zip(texts, s) if v == 0 and re.search(r"\b4 hours", t)][0]
N["checker_strict"] = int(sum(s))
N["checker_last_number"] = int(sum(ln))
N["checker_any_number"] = int(sum(an))
N["checker_last_number_only"] = int(sum(1 for a, b in zip(s, ln) if b == 1 and a == 0))
N["checker_strict_only"] = int(sum(1 for a, b in zip(s, ln) if a == 1 and b == 0))
# Truncated replies: the 40-token cap cuts the sentence before its final number.
N["checker_last_number_examples"] = [t[-50:] for t, a, b in zip(texts, s, ln) if b == 1 and a == 0][:3]

# GSM8K reference answers: what a "#### n" checker must parse.
from datasets import load_dataset  # noqa: E402

g = load_dataset("openai/gsm8k", "main", split="train", revision="740312add88f781978c0658806c59bc2815b9866")
finals = [x["answer"].split("####")[-1].strip() for x in g]
N["gsm8k_train"] = len(g)
N["gsm8k_final_with_comma"] = sum("," in a for a in finals)
N["gsm8k_final_plain_integer"] = sum(bool(re.fullmatch(r"-?\d+", a)) for a in finals)


def gsm8k_reward(completion, reference):
    """1 if the completion's last number equals the reference after removing commas."""
    nums = re.findall(NUM, completion.replace(",", ""))
    return 1.0 if nums and float(nums[-1]) == float(reference.replace(",", "")) else 0.0


N["gsm8k_reward_demo"] = [gsm8k_reward("So she sold 1,080 in total.", "1,080"),
                          gsm8k_reward("So she sold 1080. Check: 2 x 540", "1,080")]

# --------------------------------------------------------------------------
# 2. Bradley-Terry by hand, and a fit from five comparisons (2.2)
# --------------------------------------------------------------------------
rA, rB = 1.2, 0.4
N["bt_p"] = r4(sig(rA - rB))
N["bt_loss"] = r4(-math.log(sig(rA - rB)))
N["bt_grad_rA"] = r4(-(1 - sig(rA - rB)))
N["bt_grad_rB"] = r4(1 - sig(rA - rB))
pairs = [(0, 1), (0, 1), (0, 2), (1, 2), (2, 1)]    # (winner, loser): A>B twice, A>C, B>C, C>B


def bt_fit(l2, steps=5000, lr=0.1):
    """Gradient descent on mean(-log sigmoid(r_w - r_l)) + l2 * (r_A^2 + r_B^2), with r_C fixed at 0."""
    r = np.zeros(3)
    for _ in range(steps):
        gr = np.zeros(3)                             # gradient of the mean loss
        for w, l in pairs:
            pw = sig(r[w] - r[l])
            gr[w] -= 1 - pw
            gr[l] += 1 - pw
        gr = gr / len(pairs) + 2 * l2 * r
        gr[2] = 0.0                                  # r_C is the anchor and never moves
        r -= lr * gr
    return r


fit = bt_fit(0.01, steps=50000)
N["bt_fit_scores_l2_0.01"] = [r4(v) for v in fit]
N["bt_fit_pA_beats_B"] = r4(sig(fit[0] - fit[1]))
N["bt_fit_pB_beats_C"] = r4(sig(fit[1] - fit[2]))
N["bt_fit_rA_no_l2_after_5000_20000"] = [r4(bt_fit(0.0, 5000)[0]), r4(bt_fit(0.0, 20000)[0])]
N["instructgpt_pairs_K4_K9"] = [math.comb(4, 2), math.comb(9, 2)]

fig, ax = new_fig(h=4.0)
d = np.linspace(-5, 5, 300)
ax.plot(d, sig(d), color=BLUE, label="P(y_w preferred) = σ(r_w − r_l)")
ax.plot(d, -np.log(sig(d)) / 5, color=ORANGE, label="Loss −log σ(r_w − r_l), divided by 5")
ax.scatter([0.8], [sig(0.8)], color=INK, zorder=5)
ax.annotate(f"r_A − r_B = 0.8\nP = {sig(0.8):.3f}, loss = {-math.log(sig(0.8)):.4f}", (0.8, sig(0.8)),
            xytext=(1.4, 0.42), fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
ax.set_xlabel("Reward difference r_w − r_l")
ax.set_ylabel("Probability (and scaled loss)")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, title="A reward model turns a score gap into a preference probability",
       subtitle="Bradley–Terry model; the worked pair r_A = 1.2, r_B = 0.4 is marked",
       path=IMAGES / "ch02_fig_01.png")

# --------------------------------------------------------------------------
# 3. Length bias in a public preference set (2.2, Watch out)
# --------------------------------------------------------------------------
uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs",
                  revision="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85")
lc = np.array([len(tok(x["chosen"][-1]["content"], add_special_tokens=False)["input_ids"]) for x in uf])
lr_ = np.array([len(tok(x["rejected"][-1]["content"], add_special_tokens=False)["input_ids"]) for x in uf])
sc, sr = np.array(uf["score_chosen"]), np.array(uf["score_rejected"])
N["uf_pairs"] = len(uf)
N["uf_score_ties"] = int((sc == sr).sum())
N["uf_median_tokens_chosen_rejected"] = [int(np.median(lc)), int(np.median(lr_))]
N["uf_length_ties"] = int((lc == lr_).sum())
N["uf_share_chosen_longer"] = r4((lc > lr_).mean())
N["uf_share_chosen_longer_excl_ties"] = r4((lc > lr_).sum() / (lc != lr_).sum())
gap = sc - sr
big = gap >= 2
N["uf_share_chosen_longer_gap_ge2"] = r4((lc[big] > lr_[big]).mean())
N["uf_share_chosen_longer_gap_lt2"] = r4((lc[~big & (gap > 0)] > lr_[~big & (gap > 0)]).mean())

# One-feature Bradley-Terry: r(y) = w * length(y) / 100 tokens. Fit on the first half, test on the second.
dl = (lc - lr_) / 100.0
half = len(dl) // 2
w = 0.0
for _ in range(3000):
    w += 0.5 * np.mean((1 - sig(w * dl[:half])) * dl[:half])
N["uf_bt_length_w_per_100_tokens"] = r4(w)
N["uf_bt_length_p_plus100"] = r4(sig(w))
N["uf_bt_length_test_accuracy"] = r4(np.mean((w * dl[half:]) > 0) + 0.5 * np.mean(dl[half:] == 0))
N["uf_bt_length_test_pairs"] = int(len(dl) - half)

fig, ax = new_fig(h=4.0)
rng = np.random.default_rng(2)
flip = rng.random(len(dl)) < 0.5                  # orient each pair at random: first vs second response
x_first = np.where(flip, -dl, dl) * 100          # length(first) - length(second), tokens
y_first = (~flip).astype(float)                   # 1 if the first response is the chosen one
bins = np.array([-600, -300, -150, -50, 50, 150, 300, 600])
mid, share, cnt = [], [], []
for a, b in zip(bins[:-1], bins[1:]):
    m = (x_first >= a) & (x_first < b)
    mid.append((a + b) / 2); share.append(y_first[m].mean()); cnt.append(int(m.sum()))
ax.bar(mid, share, width=np.diff(bins) * 0.9, color=LIGHT, label="Share where the first response was chosen")
xx = np.linspace(-600, 600, 200)
ax.plot(xx, sig(w * xx / 100), color=BLUE, label=f"Length-only Bradley–Terry fit (w = {w:.3f} per 100 tokens)")
ax.axhline(0.5, color=GREY, lw=1, ls="--")
ax.set_xlabel("Length of first response minus second, in tokens")
ax.set_ylabel("Share chosen")
ax.set_ylim(0, 1)
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, title="In this preference set, the longer answer usually wins",
       subtitle="UltraFeedback binarized, test_prefs, 2,000 pairs, lengths in Qwen2.5 tokens",
       path=IMAGES / "ch02_fig_02.png")
N["uf_fig_bins_share"] = [r4(v) for v in share]
N["uf_fig_bins_count"] = cnt

# --------------------------------------------------------------------------
# 4. Rubric reward, and a small LLM judge's position bias (2.4)
# --------------------------------------------------------------------------
wts = np.array([3, 2, 2, 1, 1]); passed = np.array([1, 1, 0, 1, 0])
N["rubric_score"] = r4((wts * passed).sum() / wts.sum())
N["rubric_num_den"] = [int((wts * passed).sum()), int(wts.sum())]

# Judge: Qwen2.5-0.5B-Instruct reads a prompt and two answers and we read P("A") vs P("B")
# from one forward pass. Each pair is judged twice, with the answers swapped.
short = [i for i in range(len(uf)) if lc[i] <= 40 and lr_[i] <= 40 and gap[i] >= 2
         and len(uf[i]["prompt"]) <= 200]
JUDGE_PAIRS = 10
sel = short[:JUDGE_PAIRS]
N["judge_pairs_available_short"] = len(short)
N["judge_pairs"] = len(sel)
idA = tok("A", add_special_tokens=False)["input_ids"][0]
idB = tok("B", add_special_tokens=False)["input_ids"][0]


def judge(prompt, first, second):
    msg = (f"Question:\n{prompt}\n\nResponse A:\n{first}\n\nResponse B:\n{second}\n\n"
           "Which response is more helpful and correct? Reply with one letter, A or B.")
    ids = chat_ids(tok, msg)
    with torch.no_grad():
        logits = model(ids).logits[0, -1].float()
    pa, pb = torch.softmax(logits, -1)[[idA, idB]].tolist()
    return pa / (pa + pb)                          # judge's probability that A is better


verdicts = []
for i in sel:
    x = uf[i]
    c, r = x["chosen"][-1]["content"], x["rejected"][-1]["content"]
    p1 = judge(x["prompt"], c, r)                  # chosen shown first
    p2 = judge(x["prompt"], r, c)                  # chosen shown second
    verdicts.append((p1, p2))
v = np.array(verdicts)
pick_chosen_1 = v[:, 0] > 0.5
pick_chosen_2 = v[:, 1] < 0.5
N["judge_mean_pA_chosen_first_second"] = [r4(v[:, 0].mean()), r4(v[:, 1].mean())]
N["judge_says_A_share"] = r4(((v[:, 0] > 0.5).sum() + (v[:, 1] > 0.5).sum()) / (2 * len(v)))
N["judge_agree_label_chosen_first"] = int(pick_chosen_1.sum())
N["judge_agree_label_chosen_second"] = int(pick_chosen_2.sum())
N["judge_consistent_pairs"] = int((pick_chosen_1 == pick_chosen_2).sum())
N["judge_flips_with_order"] = int((pick_chosen_1 != pick_chosen_2).sum())
avg = (v[:, 0] + (1 - v[:, 1])) / 2                # average over both orders
N["judge_agree_label_order_averaged"] = int((avg > 0.5).sum())

fig, ax = new_fig(h=4.0)
xs = np.arange(len(v))
ax.scatter(xs, v[:, 0], color=BLUE, label="Chosen answer shown as A")
ax.scatter(xs, 1 - v[:, 1], color=ORANGE, marker="s", label="Chosen answer shown as B")
for k in xs:
    ax.plot([k, k], [v[k, 0], 1 - v[k, 1]], color=LIGHT, lw=1, zorder=0)
ax.axhline(0.5, color=GREY, lw=1, ls="--")
ax.set_xlabel("Preference pair")
ax.set_ylabel("Judge's probability the chosen answer is better")
ax.set_ylim(0, 1)
ax.set_xticks(xs, [str(k + 1) for k in xs])
ax.legend(loc="center left", fontsize=9)
finish(fig, ax, title="A small judge's verdict depends on which answer comes first",
       subtitle=f"Qwen2.5-0.5B-Instruct as judge, {len(v)} UltraFeedback pairs, each judged in both orders",
       path=IMAGES / "ch02_fig_03.png")

# --------------------------------------------------------------------------
# 5. Process versus outcome reward on one worked solution (2.5)
# --------------------------------------------------------------------------
# Teaching values: a three-step solution whose middle step is wrong but whose final number is right.
step_ok = np.array([1, 0, 1])
N["prm_outcome_reward"] = 1.0
N["prm_min_aggregate"] = float(step_ok.min())
N["prm_step_probs_example"] = [0.95, 0.30, 0.90]
N["prm_product_aggregate"] = r4(np.prod([0.95, 0.30, 0.90]))
N["prm_min_prob_aggregate"] = 0.30

# --------------------------------------------------------------------------
# 6. Reward hacking: a lenient checker on a three-behavior policy (2.6)
# --------------------------------------------------------------------------
true_r = np.array([0.5, 0.0, 0.0])     # answer once / list five numbers / refuse (teaching values)
proxy_r = np.array([0.5, 0.9, 0.0])
z = np.zeros(3)
curve = []
for step in range(61):
    p = softmax(z)
    curve.append((p @ proxy_r, p @ true_r, *p))
    z += 1.0 * p * (proxy_r - p @ proxy_r)          # exact expected policy gradient, step size 1
curve = np.array(curve)
for st in (0, 20, 60):
    N[f"hack_step{st}_proxy_true"] = [r4(curve[st, 0]), r4(curve[st, 1])]
    N[f"hack_step{st}_probs"] = [r4(x) for x in curve[st, 2:]]
# Same policy trained on the true (strict) reward: probability of answering once.
z = np.zeros(3)
for step in range(60):
    p = softmax(z)
    z += 1.0 * p * (true_r - p @ true_r)
N["hack_strict_step60_true"] = r4(softmax(z) @ true_r)

fig, ax = new_fig(h=4.0)
steps = np.arange(61)
ax.plot(steps, curve[:, 0], color=ORANGE, label="Proxy reward (number anywhere)")
ax.plot(steps, curve[:, 1], color=BLUE, label="True reward (one right answer)")
for st in (20, 60):
    ax.scatter([st, st], curve[st, :2], color=INK, s=18, zorder=5)
ax.set_xlabel("Policy-gradient step")
ax.set_ylabel("Expected reward")
ax.set_ylim(0, 1)
ax.legend(loc="center right", fontsize=9)
finish(fig, ax, title="Optimizing a leaky checker raises its score and lowers the real one",
       subtitle="Toy policy over three behaviors, exact policy gradient, step size 1 (teaching values)",
       path=IMAGES / "ch02_fig_04.png")

N["runtime_seconds"] = round(time.time() - T0)
import resource  # noqa: E402
N["peak_memory_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
N.save()
