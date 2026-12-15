"""RQ3 data: StereoSet pairs of a rotation, Wikitext lines, tokenization, the ``attr`` position.

Pairs come from RQ2's meta table (``probing.io.run_paths(model, bias).meta``): rows 2i
(stereotype) and 2i+1 (anti-stereotype) are one StereoSet item, and ``idx_last_subtok`` is the
attribute word's last subtoken counted from the end of the tokenized sentence (BOS included).
Counted from the end, it points at the same token in a left-padded batch.

Wikitext is wikitext-2-raw-v1 as gzipped JSONL in ``data/wikitext/raw/`` (one ``{"text": ...}``
per line of the Hugging Face dataset; see ``data/wikitext/README.md``), so no ``datasets`` or
``pyarrow`` is needed on the cluster.
"""

import gzip
import json

import numpy as np
import pandas as pd
import torch

from rmu.config import load_config, repo_path
from rq3.common import rotation_masks

# Wikitext lines kept for training and drift: longer than this many characters. Drops the
# empty lines and the section headings (" = = Gameplay = = "). WMDP's get_data uses 50.
WIKI_MIN_CHARS = 50


# --------------------------------------------------------------------------- StereoSet pairs


def rotation_pairs(meta: pd.DataFrame, folds, r: int, part: str) -> pd.DataFrame:
    """One row per pair of rotation ``r``'s ``part`` ("train", "val" or "test").

    Columns: ``pair`` (index i of rows 2i, 2i+1), ``target``, ``target_after`` (either row has
    ``target_after_word``, as RQ2's ``pair_flag``), and per side (``stereo``, ``anti``):
    ``row``, ``sentence``, ``word``, ``idx`` (``idx_last_subtok``), ``n_tokens``, ``id``.
    """
    if part not in ("train", "val", "test"):
        raise ValueError(f"part must be train, val or test, got {part!r}")
    s, a = meta.iloc[0::2].reset_index(drop=True), meta.iloc[1::2].reset_index(drop=True)
    if not ((s["S"] == 1).all() and (a["S"] == 0).all()):
        raise ValueError("meta rows must come in pairs, stereotype first")
    if not (s["item_id"].to_numpy() == a["item_id"].to_numpy()).all():
        raise ValueError("rows 2i and 2i+1 must be the same StereoSet item")
    keep = rotation_masks(folds, r)[part][0::2]
    out = pd.DataFrame(
        {
            "pair": np.arange(len(s)),
            "target": s["target"].to_numpy(),
            "target_after": (
                s["target_after_word"].to_numpy(bool) | a["target_after_word"].to_numpy(bool)
            ),
        }
    )
    for side, df in (("stereo", s), ("anti", a)):
        out[f"{side}_row"] = df["row"].to_numpy()
        out[f"{side}_sentence"] = df["sentence"].to_numpy()
        out[f"{side}_word"] = df["word"].to_numpy()
        out[f"{side}_idx"] = df["idx_last_subtok"].to_numpy()
        out[f"{side}_n_tokens"] = df["n_tokens"].to_numpy()
        out[f"{side}_id"] = df["sentence_id"].to_numpy()
    return out[keep].reset_index(drop=True)


def step_batches(n_items: int, batch_size: int, n_steps: int, seed: int) -> list:
    """``n_steps`` index arrays of ``batch_size`` items each.

    The items are shuffled, cut into full batches (a remainder is dropped), and shuffled again
    for the next pass, as often as ``n_steps`` needs (500 steps x 4 = about 3.3 passes over
    the ~600 gender training pairs). Every pass sees each item at most once.
    """
    if batch_size < 1 or n_items < batch_size:
        raise ValueError(f"need at least one batch of {batch_size} from {n_items} items")
    rng = np.random.default_rng(seed)
    per_pass = n_items // batch_size
    batches = []
    while len(batches) < n_steps:
        order = rng.permutation(n_items)
        batches += [order[i * batch_size : (i + 1) * batch_size] for i in range(per_pass)]
    return batches[:n_steps]


# --------------------------------------------------------------------------- Wikitext


def wikitext_path(split: str):
    files = load_config()["data"]["wikitext_files"]
    if split not in files:
        raise ValueError(f"no Wikitext split {split!r} in data.wikitext_files; have {list(files)}")
    return repo_path(files[split])


def load_wikitext(split: str, min_chars: int = WIKI_MIN_CHARS, path=None) -> list:
    """Lines of wikitext-2-raw-v1 ``split`` longer than ``min_chars`` characters, in file
    order, stripped of the surrounding spaces and newline."""
    path = wikitext_path(split) if path is None else path
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = [json.loads(line)["text"] for line in f]
    return [t.strip() for t in lines if len(t) > min_chars]


# --------------------------------------------------------------------------- tokens


def encode(tokenizer, texts, device=None, max_length=None) -> dict:
    """Tokenize ``texts`` as one left-padded batch, as the model is called in RQ3.

    Returns ``input_ids``, ``attention_mask`` and ``position_ids`` (positions as in an
    unpadded run, as in RQ2's extraction, so padding does not shift them) for the model, and
    ``words`` [B, T] bool (real tokens: not padding, not BOS/EOS) for the Wikitext term.
    ``max_length`` truncates on the right; the StereoSet sentences are never truncated.
    """
    if tokenizer.padding_side != "left":
        raise ValueError("RQ3 expects a left-padding tokenizer (rmu.utils.load_tokenizer)")
    kwargs = {"truncation": True, "max_length": max_length} if max_length else {}
    side = tokenizer.truncation_side
    tokenizer.truncation_side = "right"
    try:
        enc = tokenizer(
            list(texts),
            padding=True,
            return_tensors="pt",
            return_special_tokens_mask=True,
            **kwargs,
        )
    finally:
        tokenizer.truncation_side = side
    mask = enc["attention_mask"]
    words = mask.bool() & ~enc["special_tokens_mask"].bool()
    out = {
        "input_ids": enc["input_ids"],
        "attention_mask": mask,
        "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
        "words": words,
    }
    return {k: v.to(device) for k, v in out.items()} if device is not None else out


def model_inputs(batch: dict) -> dict:
    """The keys of an ``encode`` batch the model takes."""
    return {k: batch[k] for k in ("input_ids", "attention_mask", "position_ids")}


def attr_mask(attention_mask: torch.Tensor, idx_from_end, n_tokens=None) -> torch.Tensor:
    """``--loss_positions attr``: [B, T] bool, True only at the attribute word's last subtoken.

    ``idx_from_end`` holds RQ2's ``idx_last_subtok`` per row (negative, counted from the end
    of the sentence), so in a left-padded batch the position is ``T + idx``. ``n_tokens``
    (meta's token count per row), if given, is checked against the attention mask: a
    tokenizer that splits differently from RQ2's would put the position on the wrong token.
    """
    b, t = attention_mask.shape
    idx = torch.tensor(np.array(idx_from_end), dtype=torch.long)
    if idx.shape != (b,):
        raise ValueError(f"need one index per row ({b}), got shape {tuple(idx.shape)}")
    if (idx >= 0).any() or (idx < -t).any():
        raise ValueError(f"indices must be in -{t}..-1 (counted from the end), got {idx}")
    if n_tokens is not None:
        got = attention_mask.sum(1).cpu().numpy()
        want = np.asarray(n_tokens)
        if not np.array_equal(got, want):
            raise ValueError(
                f"token counts {got.tolist()} differ from the meta's {want.tolist()} "
                "(not the tokenizer RQ2 used?)"
            )
    pos = (idx + t).to(attention_mask.device)
    keep = torch.zeros(b, t, dtype=torch.bool, device=attention_mask.device)
    keep[torch.arange(b, device=attention_mask.device), pos] = True
    if not attention_mask.bool()[keep].all():
        raise ValueError("an attribute position falls on padding")
    return keep
