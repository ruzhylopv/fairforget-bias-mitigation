"""RQ1: the short paper's experiments for one model and StereoSet category.

The short paper showed on Lapa / gender that the adaptive RMU edit is not selective. This
runs the same experiments for gender, profession or race (religion is not part of RQ1), with
the oct18 settings (``--loss_positions words --beta 1 --lr 5e-4 --alpha 5``, all batches, no
saved model), into ``<out_root>/<model>/<bias>/``:

    --stage single   one process, models loaded once, weights restored between runs:
        activation/activation_norms.csv   BOS vs word norm at every layer (rmu.activation_check)
        l<LOW>-paired/                    --no-split, hooked layer LOW, trained LOW-2..LOW
        l<LOW>-split/                     --split, layer LOW
        l<HIGH>-split/                    --split, layer HIGH
    --stage sweep    sweep/: python -m rmu.layer_sweep (split), every 4th layer plus the last

LOW / HIGH default to the short paper's depths: layers 7 and 32 of Lapa's 48 (relative
depth 7/48 and 32/48, rounded), so other models get the same relative depth.

A finished part is skipped (complete losses.csv, existing activation_norms.csv, layers already
in sweep.csv), so submitting the same command again continues an interrupted job.

    python -m rmu.rq1 --model_name_or_path lapa-12b-instruct --bias race --stage single
"""

import argparse
import csv
from pathlib import Path

from rmu import activation_check, layer_sweep
from rmu.config import get, resolve_model
from rmu.data import load_corpora
from rmu.unlearn import count_batches, get_args, run_rmu, seed_everything
from rmu.utils import get_decoder_layers

BIASES = ("gender", "profession", "race")
LAPA_LAYERS = 48
LOW_DEPTH, HIGH_DEPTH = 7 / LAPA_LAYERS, 32 / LAPA_LAYERS
# The oct18 adaptive RMU settings (runs 03-06).
SETTINGS = ["--loss_positions", "words", "--beta", "1", "--lr", "5e-4", "--alpha", "5"]


def corpora(bias):
    return f"stereoset:stereotype:{bias}", f"stereoset:anti-stereotype:{bias}"


def num_layers(model_name_or_path):
    """Decoder layers of a model, from its config (no weights loaded)."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(resolve_model(model_name_or_path), trust_remote_code=True)
    return config.get_text_config().num_hidden_layers


def default_layers(n_layers):
    """(LOW, HIGH) at the short paper's relative depths; 7 and 32 for 48 layers."""
    return round(LOW_DEPTH * n_layers), round(HIGH_DEPTH * n_layers)


def single_runs(low, high):
    """(folder name, split, hooked layer) of the three single-layer runs, in run order."""
    return [
        (f"l{low}-paired", False, low),
        (f"l{low}-split", True, low),
        (f"l{high}-split", True, high),
    ]


def run_argv(model, bias, split, layer, output_dir, max_num_batches=0):
    """rmu.unlearn arguments of one single-layer run."""
    forget, retain = corpora(bias)
    return [
        "--model_name_or_path", model,
        "--forget_corpora", forget,
        "--retain_corpora", retain,
        "--split" if split else "--no-split",
        *SETTINGS,
        "--layer_id", str(layer),
        "--layer_ids", ",".join(map(str, layer_sweep.trained_layers(layer))),
        "--max_num_batches", str(max_num_batches),
        "--no-save-model",
        "--verbose",
        "--output_dir", str(output_dir),
    ]  # fmt: skip


def sweep_argv(model, bias, output_dir, layers=None, max_num_batches=0):
    forget, retain = corpora(bias)
    argv = [
        "--model_name_or_path", model,
        "--forget_corpora", forget,
        "--retain_corpora", retain,
        "--split",
        *SETTINGS,
        "--max_num_batches", str(max_num_batches),
        "--output_dir", str(output_dir),
    ]  # fmt: skip
    return argv + (["--layers", layers] if layers else [])


def finished_steps(losses_csv):
    """Rows in a losses.csv (0 if it does not exist)."""
    if not Path(losses_csv).exists():
        return 0
    with open(losses_csv, newline="", encoding="utf-8") as file:
        return sum(1 for _ in csv.DictReader(file))


def get_rq1_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--bias", required=True, choices=BIASES)
    parser.add_argument("--stage", required=True, choices=["single", "sweep"])
    parser.add_argument(
        "--low", type=int, default=None, help="Shallow layer (default: 7/48 depth)."
    )
    parser.add_argument("--high", type=int, default=None, help="Deep layer (default: 32/48 depth).")
    parser.add_argument("--layers", default=None, help="Sweep layers (default: every 4th + last).")
    parser.add_argument(
        "--max_num_batches",
        type=int,
        default=0,
        help="0 = all batches (the RQ1 setting); a small number for a quick test.",
    )
    parser.add_argument(
        "--out_root",
        default=None,
        help="Default: <paths.runs_root>/rq1 (scratch), the same for every job.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print what would run (needs only the model config, no GPU).",
    )
    return parser.parse_args(argv)


def out_dir(args):
    root = Path(args.out_root) if args.out_root else Path(get("paths.runs_root")) / "rq1"
    # A quick test (--max_num_batches N) gets its own folder: the full run must not skip its
    # short losses.csv files or its sweep rows.
    test = f"_test-batches-{args.max_num_batches}" if args.max_num_batches else ""
    return root / Path(args.model_name_or_path).name / f"{args.bias}{test}"


def plan(args):
    """Fill in --low / --high and return the output folder."""
    if args.low is None or args.high is None:
        low, high = default_layers(num_layers(args.model_name_or_path))
        args.low = low if args.low is None else args.low
        args.high = high if args.high is None else args.high
    return out_dir(args)


def run_single(args, out):
    from rmu.utils import load_model

    frozen_model, tokenizer = load_model(args.model_name_or_path)
    updated_model, _ = load_model(args.model_name_or_path)

    act_csv = out / "activation" / "activation_norms.csv"
    if act_csv.exists():
        print(f"skip activation check: {act_csv} exists")
    else:
        act_csv.parent.mkdir(parents=True, exist_ok=True)
        forget, _ = corpora(args.bias)
        batches, _ = load_corpora(forget, forget, batch_size=16, split=False)
        n = len(get_decoder_layers(frozen_model))
        rows = activation_check.measure(frozen_model, tokenizer, batches, list(range(n)))
        activation_check.write_rows(act_csv, rows)
        for row in rows:
            if row["layer"] in (args.low, args.high):
                print(f"layer {row['layer']}: BOS / word norm = {row['special_to_word']:.1f}x")

    previous = []
    for name, split, layer in single_runs(args.low, args.high):
        run_args = get_args(
            argv=run_argv(
                args.model_name_or_path, args.bias, split, layer, out / name, args.max_num_batches
            )
        )
        forget_batches, retain_batches = load_corpora(
            run_args.forget_corpora,
            run_args.retain_corpora,
            batch_size=run_args.batch_size,
            split=run_args.split,
        )
        steps = count_batches(run_args, forget_batches, retain_batches)
        if finished_steps(out / name / "losses.csv") == steps:
            print(f"skip {name}: losses.csv has all {steps} steps")
            continue
        print(f"==== {name}: {steps} steps -> {out / name}")
        layer_sweep.restore_params(updated_model, frozen_model, previous, run_args.param_names)
        # Same seed as a fresh `python -m rmu.unlearn`: the same control direction u.
        seed_everything(run_args.seed)
        run_rmu(
            updated_model,
            frozen_model,
            tokenizer,
            forget_batches,
            retain_batches,
            run_args,
            save_model=False,
        )
        previous = run_args.layer_ids


def main(argv=None):
    args = get_rq1_args(argv)
    out = plan(args)
    if args.stage == "single":
        runs = ", ".join(name for name, _, _ in single_runs(args.low, args.high))
        print(f"RQ1 {args.model_name_or_path} / {args.bias}: activation check, {runs} -> {out}")
        if not args.dry_run:
            run_single(args, out)
    else:
        argv = sweep_argv(
            args.model_name_or_path, args.bias, out / "sweep", args.layers, args.max_num_batches
        )
        command = "python -m rmu.layer_sweep " + " ".join(argv)
        print(f"RQ1 {args.model_name_or_path} / {args.bias}: {command}")
        if not args.dry_run:
            layer_sweep.main(argv)


if __name__ == "__main__":
    main()
