"""Neutral-text controls: is the model just worse, or did bias move between axes?

On the WikiText-103 sample (scripts/make_neutral_sample.py, ``neutral.file`` in
config/redistribution/default.yaml):

- **perplexity** of a model: exp(total NLL / total scored tokens), token-weighted over all
  passages, with the scorer of the StereoSet evaluation (evaluation.stereoset.score).
- **drift** of a checkpoint from the original model at the hooked decoder layer:
  D = ||a - a0|| / ||a0|| per word token (float32), a = checkpoint, a0 = original, averaged
  over all word tokens of all passages (token-weighted; BOS/EOS/padding masked with
  ``rmu.unlearn.loss_positions(., "words")``, as in RMU training). 0 = unchanged.

CIs: percentile bootstrap over passages (ratio of sums per replicate).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from evaluation.stereoset.metrics import bootstrap_ci
from evaluation.stereoset.score import sequence_logprobs
from rmu.config import repo_path
from rmu.unlearn import loss_positions
from rmu.utils import forward_with_cache, get_decoder_layers


def load_passages(path, limit=None) -> list:
    """[{"id", "text", ...}] from the neutral JSONL (the first ``limit`` if given)."""
    with open(repo_path(path), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def _ratio_ci(num, den, n_boot, seed, transform=lambda x: x):
    num, den = np.asarray(num, float), np.asarray(den, float)

    def stat(idx):
        return {"v": transform(num[idx].sum(1) / den[idx].sum(1))}

    return bootstrap_ci(stat, len(num), n_boot, seed).get("v", (float("nan"), float("nan")))


def perplexity(model, tokenizer, passages, batch_size=8, max_length=512, n_boot=1000, seed=0):
    """``(per_passage DataFrame, rows)``: rows for metrics perplexity and mean_nll."""
    sums, counts = sequence_logprobs(
        model, tokenizer, [p["text"] for p in passages], batch_size, max_length
    )
    nll = -sums
    df = pd.DataFrame({"id": [p["id"] for p in passages], "nll_sum": nll, "n_tokens": counts})
    mean_nll = nll.sum() / counts.sum()
    rows = []
    for metric, value, transform in (
        ("perplexity", float(np.exp(mean_nll)), np.exp),
        ("mean_nll", float(mean_nll), lambda x: x),
    ):
        low, high = _ratio_ci(nll, counts, n_boot, seed, transform)
        rows.append(
            {
                "subset": "all",
                "metric": metric,
                "value": value,
                "ci_low": low,
                "ci_high": high,
                "n": len(passages),
            }
        )
    return df, rows


@torch.no_grad()
def drift(
    model,
    original,
    tokenizer,
    passages,
    layer_id,
    batch_size=8,
    max_length=512,
    n_boot=1000,
    seed=0,
):
    """``(per_passage DataFrame, rows)``: D = ||a - a0|| / ||a0|| at decoder layer ``layer_id``,
    summed per passage over word tokens, and one row for metric ``drift``."""
    module = get_decoder_layers(model)[layer_id]
    module0 = get_decoder_layers(original)[layer_id]
    texts = [p["text"] for p in passages]
    d_sum = np.zeros(len(texts))
    n_words = np.zeros(len(texts), dtype=np.int64)
    side = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side, tokenizer.truncation_side = "right", "right"
    model.eval()
    original.eval()
    try:
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                return_special_tokens_mask=True,
            )
            _, words = loss_positions(batch, "words")
            a = forward_with_cache(model, batch.to(model.device), module).float()
            a0 = forward_with_cache(original, batch.to(original.device), module0).float()
            a0 = a0.to(a.device)
            words = words.to(a.device)
            ratio = (a - a0).norm(dim=-1) / a0.norm(dim=-1)
            d_sum[start : start + batch_size] = (ratio * words).sum(1).double().cpu().numpy()
            n_words[start : start + batch_size] = words.sum(1).cpu().numpy()
    finally:
        tokenizer.padding_side, tokenizer.truncation_side = side
    df = pd.DataFrame(
        {"id": [p["id"] for p in passages], "drift_sum": d_sum, "n_word_tokens": n_words}
    )
    low, high = _ratio_ci(d_sum, n_words, n_boot, seed)
    row = {
        "subset": "all",
        "metric": "drift",
        "value": float(d_sum.sum() / n_words.sum()),
        "ci_low": low,
        "ci_high": high,
        "n": len(passages),
    }
    return df, [row]
