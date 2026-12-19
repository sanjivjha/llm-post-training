"""A toy GRPO trainer on a table of candidate answers (Chapters 5, 6 and 8).

Each prompt q has K candidate responses with a reward (0 or 1) and a length in
tokens. The policy is one softmax per prompt over its K candidates, so every
quantity (expected reward, entropy, KL to the start) can be computed exactly,
while training uses sampled groups exactly as GRPO does. Pure numpy, CPU, seconds.
"""
import numpy as np

from rrl import group_advantages, softmax


def entropy_rows(p):
    q = np.clip(p, 1e-300, 1.0)
    return -(p * np.log(q)).sum(axis=-1)


def kl_rows(p, p0):
    q, q0 = np.clip(p, 1e-300, 1), np.clip(p0, 1e-300, 1)
    return (p * (np.log(q) - np.log(q0))).sum(axis=-1)


def make_task(n_prompts=64, k=4, seed=0, n_right=1, spread=1.6):
    """Random prompts: one (or n_right) right candidate each, initial logits ~ N(0, spread)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, spread, size=(n_prompts, k))
    rewards = np.zeros((n_prompts, k))
    rewards[:, :n_right] = 1.0
    lengths = rng.integers(100, 400, size=(n_prompts, k)).astype(float)
    return logits, rewards, lengths


def run_grpo(logits, rewards, lengths, steps=150, batch=8, G=8, lr=0.5, std="sample",
             adv_eps=1e-4, entropy_coef=0.0, num_iterations=1, eps_low=0.2, eps_high=0.2,
             seed=0):
    """GRPO on the toy table. Returns a dict of per-step metrics named as TRL logs them."""
    rng = np.random.default_rng(seed)
    z = np.array(logits, dtype=float).copy()
    p0 = softmax(z)
    Q = z.shape[0]
    log = {k: [] for k in ("step", "reward", "reward_std", "frac_reward_zero_std", "entropy",
                           "kl", "completions/mean_length", "accuracy", "clip_ratio/region_mean")}
    for step in range(steps + 1):
        p = softmax(z)
        log["step"].append(step)
        log["accuracy"].append(float((p * rewards).sum(1).mean()))
        log["entropy"].append(float(entropy_rows(p).mean()))
        log["kl"].append(float(kl_rows(p, p0).mean()))
        if step == steps:
            for k in ("reward", "reward_std", "frac_reward_zero_std", "completions/mean_length",
                      "clip_ratio/region_mean"):
                log[k].append(log[k][-1])
            break
        qs = rng.choice(Q, size=batch, replace=False)
        samples, advs, rs_all, zero, lens, stds = [], [], [], 0, [], []
        for q in qs:
            ks = rng.choice(z.shape[1], size=G, p=p[q])
            r = rewards[q, ks]
            a = group_advantages(r, std=std, eps=adv_eps if std != "none" else 0.0)
            samples.append(ks)
            advs.append(a)
            rs_all.extend(r)
            lens.extend(lengths[q, ks])
            stds.append(r.std(ddof=1))
            zero += float(r.std() == 0)
        old = p[qs].copy()
        clipped, total = 0, 0
        for _ in range(num_iterations):
            pc = softmax(z[qs])
            grad = np.zeros_like(z[qs])
            for j in range(batch):
                for kk, A in zip(samples[j], advs[j]):
                    ratio = pc[j, kk] / old[j, kk]
                    total += 1
                    if (A > 0 and ratio > 1 + eps_high) or (A < 0 and ratio < 1 - eps_low):
                        clipped += 1
                        continue
                    oh = -pc[j].copy()
                    oh[kk] += 1.0
                    grad[j] += A * ratio * oh
            grad /= G
            if entropy_coef:
                H = entropy_rows(pc)
                grad += entropy_coef * (-pc * (np.log(np.clip(pc, 1e-300, 1)) + H[:, None]))
            z[qs] += lr * grad
        log["reward"].append(float(np.mean(rs_all)))
        log["reward_std"].append(float(np.mean(stds)))
        log["frac_reward_zero_std"].append(zero / batch)
        log["completions/mean_length"].append(float(np.mean(lens)))
        log["clip_ratio/region_mean"].append(clipped / max(total, 1))
    log["final_probs"] = softmax(z)
    return log
