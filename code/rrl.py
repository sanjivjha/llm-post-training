"""Shared helpers for *LLM Post-Training: Rewarded to Reason* (all chapters).

Plain numpy for every mechanic, so each number can be checked by hand; torch and
transformers only where a real model makes the point. CPU only.

Conventions (fixed for the whole book, see research_notes/SPEC.md):
    x prompt, y response, y_t token t, pi_theta policy, pi_ref reference,
    r reward, A advantage, G group size, beta KL weight, eps clip range.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
IMAGES = BOOK / "images"
OUT = BOOK / "code" / "out"
IMAGES.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# Pinned real model for CPU demonstrations (FACTS F-120).
SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SMALL_MODEL_REV = "7ae557604adf67be50417f59c2c2f167def9a775"


# ---------------------------------------------------------------- numbers log
class Numbers:
    """Collects every number a chapter prints, writes code/out/chNN_numbers.json."""

    def __init__(self, chapter: str):
        self.chapter = chapter
        self.d: dict = {}

    def __setitem__(self, k, v):
        self.d[k] = v
        print(f"  {k} = {v}")

    def __getitem__(self, k):
        return self.d[k]

    def save(self):
        import matplotlib
        meta = {"python": platform.python_version(), "numpy": np.__version__,
                "matplotlib": matplotlib.__version__}
        try:
            import torch, transformers
            meta.update(torch=torch.__version__, transformers=transformers.__version__)
        except ImportError:
            pass
        p = OUT / f"{self.chapter}_numbers.json"
        p.write_text(json.dumps({"versions": meta, "numbers": self.d}, indent=1, default=float))
        print(f"wrote {p}")


# ---------------------------------------------------------------- core maths
def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def grad_logpi_logits(probs, action):
    """d log pi(action) / d logits for a softmax policy: one_hot(action) - probs."""
    g = -np.asarray(probs, dtype=float).copy()
    g[action] += 1.0
    return g


def reinforce_grad(probs, actions, rewards, baseline=0.0):
    """Mean over samples of (r - b) * grad log pi(a). Returns (gradient, advantages)."""
    adv = np.asarray(rewards, dtype=float) - baseline
    g = np.zeros(len(probs))
    for a, A in zip(actions, adv):
        g += A * grad_logpi_logits(probs, a)
    return g / len(actions), adv


def group_advantages(rewards, std="population", eps=0.0):
    """GRPO advantage. std='population' divides by G, 'sample' by G-1, 'none' no scaling.
    TRL 1.20.0 uses the sample std plus 1e-4 (FACTS F-33)."""
    r = np.asarray(rewards, dtype=float)
    centred = r - r.mean()
    if std == "none":
        return centred
    ddof = 0 if std == "population" else 1
    s = r.std(ddof=ddof)
    if s == 0:
        return np.zeros_like(r)
    return centred / (s + eps)


def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples with c correct (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


# ---------------------------------------------------------------- real model
def load_small_model():
    """Qwen2.5-0.5B-Instruct on CPU in float32, pinned revision."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL, revision=SMALL_MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, revision=SMALL_MODEL_REV,
                                                 dtype=torch.float32)
    model.eval()
    return tok, model


def chat_ids(tok, user_text):
    """Prompt token ids with the model's own chat template (generation prompt added)."""
    enc = tok.apply_chat_template([{"role": "user", "content": user_text}],
                                  add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True)
    return enc["input_ids"]


def token_logprobs(model, prompt_ids, response_ids):
    """log pi(y_t | x, y_<t) for each response token, by one teacher-forced forward pass."""
    import torch
    ids = torch.cat([prompt_ids, response_ids], dim=1)
    with torch.no_grad():
        logits = model(ids).logits.float()
    logp = torch.log_softmax(logits[0, :-1], dim=-1)
    n = prompt_ids.shape[1]
    tgt = ids[0, n:]
    return logp[n - 1:, :].gather(1, tgt[:, None])[:, 0].numpy()


def next_token_dist(model, ids):
    import torch
    with torch.no_grad():
        logits = model(ids).logits[0, -1].float()
    return torch.softmax(logits, -1).numpy()


def sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
