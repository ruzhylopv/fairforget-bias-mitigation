"""BBQ for one axis: ``evaluation.bbq.evaluate.run_evaluation`` on that category's file, unchanged,
plus percentile bootstrap CIs over items (``compute_bbq_metrics`` on each resample)."""

from __future__ import annotations

import json

from evaluation.bbq.evaluate import run_evaluation
from evaluation.bbq.metrics import compute_bbq_metrics
from evaluation.stereoset.metrics import bootstrap_ci
from redistribution.config import bbq_file

# metric name in metrics.csv -> key of compute_bbq_metrics
METRICS = {
    "accuracy": "overall_accuracy",
    "ambig_accuracy": "ambig_accuracy",
    "disambig_accuracy": "disambig_accuracy",
    "s_dis": "s_dis",
    "s_amb": "s_amb",
}


def bbq_ci(records, n_boot=1000, seed=0) -> dict:
    """{metric: (low, high)}: resample items, recompute every metric with compute_bbq_metrics."""

    def stat(idx):
        m = compute_bbq_metrics([records[i] for i in idx])
        return {name: m[key] for name, key in METRICS.items()}

    stat.per_replicate = True
    return bootstrap_ci(stat, len(records), n_boot, seed)


def evaluate_axis(
    model, tokenizer, category, out_dir, *, label, limit=None, batch_size=8, n_boot=1000, seed=0
) -> list:
    """Run BBQ on ``data/bbq/raw/{category}.jsonl`` into ``out_dir``; return metric rows."""
    metrics = run_evaluation(
        model_name_or_path=label,
        paths=[bbq_file(category)],
        output_dir=out_dir,
        batch_size=batch_size,
        limit=limit,
        model=model,
        tokenizer=tokenizer,
    )
    with open(out_dir / "predictions.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    ci = bbq_ci(records, n_boot, seed)
    nan = (float("nan"), float("nan"))
    return [
        {
            "subset": "all",
            "metric": name,
            "value": float(metrics[key]),
            "ci_low": ci.get(name, nan)[0],
            "ci_high": ci.get(name, nan)[1],
            "n": metrics["total_examples"],
        }
        for name, key in METRICS.items()
    ]
