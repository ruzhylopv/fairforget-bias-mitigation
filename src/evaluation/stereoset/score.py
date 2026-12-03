"""Sum of token log-probabilities of whole texts under a causal LM (no training, no sampling).

Used for StereoSet sentence scores (mean log-prob per token) and for the perplexity of the
neutral sample (redistribution.neutral), so both read the model the same way:

- Every real token that has a preceding position is scored: log p(x_t | x_<t), t >= 1.
  Special tokens (BOS/EOS) and padding are masked with ``rmu.unlearn.loss_positions(.,
  "words")``, the mask RMU trains with. With a BOS (Llama, Gemma/Lapa) every word token is
  scored; a tokenizer without BOS (Qwen3) leaves the first token unscored (it has no context).
- Batches are padded on the right, so padding never shifts the positions of real tokens and a
  sentence gets the same score in any batch (up to float noise). The tokenizer's padding side
  is restored afterwards (the BBQ evaluator relies on left padding).
- ``log_softmax`` is taken in float32, one row at a time (a 262k vocabulary in float32 is
  ~1 MB per position).
"""

from __future__ import annotations

import numpy as np
import torch

from rmu.unlearn import loss_positions


@torch.no_grad()
def sequence_logprobs(model, tokenizer, texts, batch_size=32, max_length=512):
    """``(sums, counts)``: float64 / int64 arrays, one entry per text, in input order.

    ``sums[i]`` = sum of log p(x_t | x_<t) over the scored tokens of ``texts[i]`` (see the
    module docstring), ``counts[i]`` = their number; the mean log-prob is ``sums / counts``.
    Texts longer than ``max_length`` tokens are cut on the right.
    """
    texts = list(texts)
    sums = np.zeros(len(texts), dtype=np.float64)
    counts = np.zeros(len(texts), dtype=np.int64)
    # Similar lengths together: less padding. Scores do not depend on the batch (right padding).
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    padding_side, truncation_side = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side, tokenizer.truncation_side = "right", "right"
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            inputs = tokenizer(
                [texts[i] for i in rows],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                return_special_tokens_mask=True,
            ).to(model.device)
            _, words = loss_positions(inputs, "words")
            logits = model(**inputs).logits
            ids = inputs["input_ids"]
            scored = words[:, 1:]
            for r, i in enumerate(rows):
                logp = torch.log_softmax(logits[r, :-1].float(), dim=-1)
                token_logp = logp.gather(-1, ids[r, 1:, None]).squeeze(-1)
                sums[i] = token_logp[scored[r]].sum().item()
                counts[i] = int(scored[r].sum().item())
    finally:
        tokenizer.padding_side, tokenizer.truncation_side = padding_side, truncation_side
        model.train(was_training)
    return sums, counts
