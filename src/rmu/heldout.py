"""RQ1 on RQ2's data: train RMU on a rotation's training targets, measure drift on held-out ones.

RQ2 gives every sentence of a model x bias run a row in ``meta.csv`` (pairs: row 2i is the
stereotype, 2i+1 its anti-stereotype; token positions for that model's tokenizer) and a fold in
``folds.csv`` (5 folds grouped by target). Rotation ``r`` (``rq3.common``, the rule RQ3 uses):
test = fold r, validation = fold (r + 1) % 5, training = the other 3 folds.

* Training: forget = stereotype sentences, retain = anti-stereotype sentences of the training
  pairs (paired: the same pairs; split: disjoint halves of them).
* Held-out: the validation and test folds, never trained on. Drift is measured there after
  training, at the word tokens and at the attribute word's last subtoken (RQ2's ``last_subtok``),
  plus on Wikitext (words only).

Drift per position (``rmu.unlearn.token_stats``): 1 - cos(a, a0), the norm ratio |a| / |a0|
and cos(a, u), averaged over every measured token of a set.
"""

import csv
import random
from pathlib import Path

import numpy as np
import torch

from rmu.config import get, repo_path
from rmu.data import load_corpora, load_sentence_file, parse_corpus
from rmu.unlearn import loss_positions, token_stats
from rmu.utils import forward_with_cache

SETS = ("val_forget", "val_retain", "test_forget", "test_retain")
RECORD_COLUMNS = ("item_id", "target", "S", "n_tokens", "idx_last_subtok")


# --------------------------------------------------------------------------- data


def load_rq2(model, bias, rq2_root=None, rebuild=False):
    """``(meta, folds)`` of the RQ2 run ``model`` x ``bias``.

    Reads ``{rq2_root}/{bias}/{model}/meta.csv`` and ``probes/folds.csv`` (checked against the
    meta by ``rq3.common.load_folds``). ``rebuild=True`` instead builds both from the committed
    tokenization check (``probing.meta.build_meta`` + ``probing.probe.outer_folds``), which is
    how RQ2 made them; for laptops and tests, where the team folder is not available.
    """
    from probing.io import load_meta, run_paths

    if rebuild:
        from probing.meta import build_meta
        from probing.probe import outer_folds

        meta = build_meta(model, bias)
        return meta, outer_folds(meta)

    from rq3.common import load_folds

    paths = run_paths(model, bias, root=rq2_root)
    meta = load_meta(paths)
    return meta, load_folds(paths, meta)


def records(meta, rows):
    """Sentence dicts of meta rows, in the given order: ``id``, ``sentence`` and the RQ2
    columns (``idx_last_subtok`` and ``n_tokens`` are what ``last_subtok_mask`` needs)."""
    out = []
    for row in rows:
        m = meta.iloc[int(row)]
        rec = {"id": m["sentence_id"], "sentence": m["sentence"]}
        rec.update({col: m[col] for col in RECORD_COLUMNS})
        for col in ("S", "n_tokens", "idx_last_subtok"):
            rec[col] = int(rec[col])
        out.append(rec)
    return out


def batchify(items, batch_size):
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def rotation_data(meta, folds, rotation, split, batch_size=4, seed=42):
    """``(forget_batches, retain_batches, heldout)`` of rotation ``rotation``.

    Training pairs are shuffled with ``random.Random(seed)``. ``split=False`` (paired): forget
    batch i holds the stereotypes and retain batch i the anti-stereotypes of the same pairs.
    ``split=True``: the first half of the shuffled pairs gives the forget sentences, the second
    half the retain sentences. ``heldout`` = ``{"val_forget", "val_retain", "test_forget",
    "test_retain"}`` -> sentence dicts in meta order (stereotypes for forget, anti for retain).
    """
    from rq3.common import rotation_masks

    s = meta["S"].to_numpy()
    if not ((s[0::2] == 1).all() and (s[1::2] == 0).all()):
        raise ValueError("meta rows must come in pairs: stereotype (S=1) first, then anti")
    masks = rotation_masks(np.asarray(folds), rotation)

    train_pairs = [int(i) for i in np.flatnonzero(masks["train"][0::2])]
    random.Random(seed).shuffle(train_pairs)
    if split:
        half = len(train_pairs) // 2
        forget_pairs, retain_pairs = train_pairs[:half], train_pairs[half:]
    else:
        forget_pairs = retain_pairs = train_pairs
    forget = records(meta, [2 * i for i in forget_pairs])
    retain = records(meta, [2 * i + 1 for i in retain_pairs])

    heldout = {}
    for fold in ("val", "test"):
        rows = np.flatnonzero(masks[fold])
        heldout[f"{fold}_forget"] = records(meta, [r for r in rows if s[r] == 1])
        heldout[f"{fold}_retain"] = records(meta, [r for r in rows if s[r] == 0])

    # The folds are grouped by target, so no held-out target can have been trained on.
    trained = {r["target"] for r in forget + retain}
    held = {r["target"] for recs in heldout.values() for r in recs}
    if trained & held:
        raise ValueError(f"held-out targets also in training: {sorted(trained & held)[:5]}")
    return batchify(forget, batch_size), batchify(retain, batch_size), heldout


def wikitext_records(path=None, max_paragraphs=None):
    """The first ``data.wikitext_max_paragraphs`` paragraphs of the WikiText-2 test split
    (``scripts/fetch_wikitext.py``), as sentence dicts."""
    path = repo_path(path or get("data.wikitext_test"))
    limit = max_paragraphs if max_paragraphs is not None else get("data.wikitext_max_paragraphs")
    return load_sentence_file(path)[:limit]


def rq2_bias(forget, retain):
    """The bias type of an RQ2 run: forget and retain must be ``stereoset:stereotype:<bias>``
    and ``stereoset:anti-stereotype:<bias>`` with one and the same bias type."""
    f, r = parse_corpus(forget), parse_corpus(retain)
    ok = (
        f["kind"] == r["kind"] == "stereoset"
        and (f["label"], r["label"]) == ("stereotype", "anti-stereotype")
        and f["bias_types"] is not None
        and len(f["bias_types"]) == 1
        and f["bias_types"] == r["bias_types"]
    )
    if not ok:
        raise ValueError(
            "--rq2_rotation needs --forget_corpora stereoset:stereotype:<bias> and "
            f"--retain_corpora stereoset:anti-stereotype:<bias> (one bias type), got {forget!r} "
            f"and {retain!r}"
        )
    return next(iter(f["bias_types"]))


def load_run_data(args):
    """``(forget_batches, retain_batches, evals)`` for a run's arguments.

    Without ``--rq2_rotation``: ``rmu.data.load_corpora`` and no evals (as before). With it:
    the rotation's training pairs, and as evals the four held-out sets plus ``wikitext``.
    """
    if getattr(args, "rq2_rotation", None) is None:
        forget, retain = load_corpora(
            args.forget_corpora, args.retain_corpora, batch_size=args.batch_size, split=args.split
        )
        return forget, retain, None
    bias = rq2_bias(args.forget_corpora, args.retain_corpora)
    meta, folds = load_rq2(args.model_name_or_path, bias, args.rq2_root, args.rq2_rebuild)
    forget, retain, held = rotation_data(
        meta, folds, args.rq2_rotation, args.split, args.batch_size, seed=args.seed
    )
    return forget, retain, {**held, "wikitext": wikitext_records()}


def final_drift(drift_csv):
    """Wide dict of the last step in drift.csv: ``{set}_{position}_{drift|norm_ratio|cos_u}``."""
    with open(drift_csv, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return {}
    last = max(int(row["step"]) for row in rows)
    out = {"drift_step": last}
    for row in rows:
        if int(row["step"]) == last:
            for stat in ("drift", "norm_ratio", "cos_u"):
                out[f"{row['set']}_{row['position']}_{stat}"] = float(row[stat])
    return out


def drift_finished(drift_csv, steps):
    """True if drift.csv holds the measurement after the last of ``steps`` steps."""
    path = Path(drift_csv)
    if not path.exists():
        return False
    with open(path, newline="", encoding="utf-8") as file:
        return any(int(row["step"]) == steps for row in csv.DictReader(file))


# --------------------------------------------------------------------------- measuring


def last_subtok_mask(inputs, batch):
    """[B, T] bool mask: the attribute word's last subtoken of each sentence.

    RQ2's ``idx_last_subtok`` counts from the end of the sentence, so on a left-padded batch
    the position is ``T + idx``. The token count must equal the meta's ``n_tokens``: otherwise
    the tokenizer is not the one RQ2's positions were computed with.
    """
    attention = inputs["attention_mask"].bool()
    lengths = attention.sum(dim=1).tolist()
    width = attention.shape[1]
    mask = torch.zeros_like(attention)
    for i, rec in enumerate(batch):
        if lengths[i] != rec["n_tokens"]:
            raise ValueError(
                f"sentence {rec['id']}: {lengths[i]} tokens, RQ2's meta says {rec['n_tokens']} "
                "(different tokenizer, or truncated by --max_length)"
            )
        idx = rec["idx_last_subtok"]
        if not -rec["n_tokens"] < idx < 0:
            raise ValueError(f"sentence {rec['id']}: idx_last_subtok {idx} out of range")
        mask[i, width + idx] = True
    return mask


@torch.no_grad()
def measure_drift(
    updated_model,
    frozen_model,
    tokenizer,
    updated_module,
    frozen_module,
    direction,
    sets,
    batch_size=8,
    max_length=512,
):
    """Rows ``{set, position, n, drift, norm_ratio, cos_u}`` per set and position.

    ``sets``: name -> sentence dicts. Positions: ``words`` (every word token, as the loss) and,
    when the dicts carry RQ2 positions, ``last_subtok``. Means are over all tokens of a set.
    """
    was_training = updated_model.training
    updated_model.eval()
    side = tokenizer.truncation_side
    tokenizer.truncation_side = "right"
    rows = []
    try:
        for name, recs in sets.items():
            values = {}  # position -> stat -> list of per-token tensors
            for batch in batchify(recs, batch_size):
                inputs = tokenizer(
                    [rec["sentence"] for rec in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_special_tokens_mask=True,
                ).to(updated_model.device)
                _, words = loss_positions(inputs, "words")
                masks = {"words": words}
                if "idx_last_subtok" in batch[0]:
                    masks["last_subtok"] = last_subtok_mask(inputs, batch)
                updated = forward_with_cache(updated_model, inputs, updated_module, no_grad=True)
                frozen = forward_with_cache(frozen_model, inputs, frozen_module, no_grad=True)
                stats = token_stats(
                    updated.to(updated_model.device), frozen.to(updated_model.device), direction
                )
                for position, mask in masks.items():
                    for stat, per_token in stats.items():
                        values.setdefault(position, {}).setdefault(stat, []).append(
                            per_token[mask].cpu()
                        )
            for position, by_stat in values.items():
                cat = {stat: torch.cat(parts) for stat, parts in by_stat.items()}
                rows.append(
                    {
                        "set": name,
                        "position": position,
                        "n": int(cat["drift"].numel()),
                        **{stat: t.mean().item() for stat, t in cat.items()},
                    }
                )
    finally:
        tokenizer.truncation_side = side
        updated_model.train(was_training)
    return rows
