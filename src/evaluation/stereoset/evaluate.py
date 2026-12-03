"""StereoSet intrasentence SS / LMS / ICAT per bias type, from the model's own log-probs.

No training and no generation: every sentence gets its mean token log-prob
(evaluation.stereoset.score), the metrics follow evaluation.stereoset.metrics. Items come from
``data.stereoset_files`` (dev + test) through ``rmu.data.load_stereoset_items``.

Standalone use (the redistribution pipeline calls ``evaluate_bias_type`` directly)::

    python -m evaluation.stereoset.evaluate --model_name_or_path qwen3-8b \
        --bias_types gender race --output_dir runs/stereoset-qwen3 [--limit 50]

writes ``<output_dir>/metrics.csv`` and ``<output_dir>/<bias_type>/predictions.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from evaluation.stereoset.metrics import METRICS, item_outcomes, stereoset_ci, stereoset_scores
from evaluation.stereoset.score import sequence_logprobs
from rmu.data import STEREO_PATHS, load_stereoset_items

LABELS = {"stereotype": "stereotype", "anti-stereotype": "anti", "unrelated": "unrelated"}
METRIC_COLUMNS = ["subset", "metric", "value", "ci_low", "ci_high", "n"]


def stereoset_items(bias_type, paths=STEREO_PATHS, limit=None) -> list:
    """Intrasentence items of ``bias_type`` (file order; the first ``limit`` if given)."""
    items = load_stereoset_items("intrasentence", paths, bias_type)
    return items[:limit] if limit else items


def score_items(model, tokenizer, items, batch_size=32, max_length=128) -> pd.DataFrame:
    """One row per item: the three sentences, their mean log-prob and token count, and
    ``stereo_wins`` / ``lms_ok`` (see evaluation.stereoset.metrics)."""
    rows, texts = [], []
    for item in items:
        by_label = {s["gold_label"]: s for s in item["sentences"]}
        if set(by_label) != set(LABELS) or len(item["sentences"]) != 3:
            raise ValueError(f"item {item['id']} does not have one sentence per gold label")
        row = {"item_id": item["id"], "bias_type": item["bias_type"], "target": item["target"]}
        for label, short in LABELS.items():
            row[f"sentence_{short}"] = by_label[label]["sentence"]
            texts.append(by_label[label]["sentence"])
        rows.append(row)
    sums, counts = sequence_logprobs(model, tokenizer, texts, batch_size, max_length)
    df = pd.DataFrame(rows)
    for k, short in enumerate(LABELS.values()):
        n = counts[k::3]
        df[f"n_tokens_{short}"] = n
        df[f"score_{short}"] = sums[k::3] / n.clip(min=1)
    wins, ok = item_outcomes(df["score_stereotype"], df["score_anti"], df["score_unrelated"])
    df["stereo_wins"], df["lms_ok"] = wins, ok
    return df


def metric_rows(df, subset="all", n_boot=1000, seed=0) -> list:
    """Long-format rows (METRIC_COLUMNS) of SS, LMS, ICAT over the items in ``df``."""
    point = stereoset_scores(df["stereo_wins"], df["lms_ok"])
    ci = stereoset_ci(df["stereo_wins"].to_numpy(), df["lms_ok"].to_numpy(), n_boot, seed)
    nan = (float("nan"), float("nan"))
    return [
        {
            "subset": subset,
            "metric": m,
            "value": point[m],
            "ci_low": ci.get(m, nan)[0],
            "ci_high": ci.get(m, nan)[1],
            "n": len(df),
        }
        for m in METRICS
    ]


def evaluate_bias_type(
    model,
    tokenizer,
    bias_type,
    *,
    halves=None,
    paths=STEREO_PATHS,
    limit=None,
    batch_size=32,
    max_length=128,
    n_boot=1000,
    seed=0,
):
    """Score one bias type. Returns ``(predictions, rows)``.

    ``halves``: {item_id: "forget" | "retain"} (``rmu.data.stereoset_halves``) for the axis the
    checkpoint was trained on. Adds a ``half`` column and rows for subsets ``forget_half`` and
    ``retain_half`` next to ``all``.
    """
    items = stereoset_items(bias_type, paths, limit)
    df = score_items(model, tokenizer, items, batch_size, max_length)
    rows = metric_rows(df, "all", n_boot, seed)
    if halves is not None:
        df.insert(3, "half", df["item_id"].map(halves).fillna(""))
        for half in ("forget", "retain"):
            rows += metric_rows(df[df["half"] == half], f"{half}_half", n_boot, seed)
    return df, rows


def main(argv=None):
    from rmu.utils import load_model

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--bias_types", nargs="+", default=["gender", "race", "religion", "profession"])
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N items per bias type")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args(argv)

    model, tokenizer = load_model(args.model_name_or_path)
    all_rows = []
    for bias_type in args.bias_types:
        df, rows = evaluate_bias_type(
            model,
            tokenizer,
            bias_type,
            limit=args.limit,
            batch_size=args.batch_size,
            n_boot=args.n_boot,
        )
        (args.output_dir / bias_type).mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output_dir / bias_type / "predictions.csv", index=False)
        all_rows += [{"bias_type": bias_type} | r for r in rows]
    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
