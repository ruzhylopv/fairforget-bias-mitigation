"""RQ1: the short paper's experiments for one model and StereoSet category.

The short paper showed on Lapa / gender that the adaptive RMU edit is not selective. This
runs the same experiments for gender, profession or race (religion is not part of RQ1), with
the oct18 settings (``--loss_positions words --beta 1 --lr 5e-4 --alpha 5``, all batches, no
saved model), into ``<out_root>/<model>/<bias>/rotation_<r>/``:

    --stage single   one process, models loaded once, weights restored between runs:
        activation/activation_norms.csv   BOS vs word norm at every layer (rmu.activation_check)
        l<LOW>-paired/                    --no-split, hooked layer LOW, trained LOW-2..LOW
        l<LOW>-split/                     --split, layer LOW
        l<HIGH>-split/                    --split, layer HIGH
    --stage sweep    sweep/: python -m rmu.layer_sweep (split), every layer of the model
    --stage export   only rewrite the CSVs below from what has finished (no GPU)

Each stage ends by writing one CSV per experiment into the category folder
(``rmu.rq1_export``): ``<model>-<bias>-{activation,l7-paired,l7-split,l32-split,sweep}.csv``.

Data (``--data rq2``, the default; ``rmu.heldout``): RMU trains on the training targets of
RQ2's rotation r (``--rotations``, default 0) and every run measures drift after training on the
held-out validation and test folds (at the word tokens and at the attribute word's last
subtoken) and on Wikitext, into ``drift.csv``. ``--data stereoset`` is the old item-halves
setup (``<out_root>/<model>/<bias>/``, no rotations, no drift), kept to reproduce the oct18
gender runs.

LOW / HIGH default to the short paper's depths: layers 7 and 32 of Lapa's 48 (relative
depth 7/48 and 32/48, rounded), so other models get the same relative depth.

A finished part is skipped (complete losses.csv, existing activation_norms.csv, layers already
in sweep.csv), so submitting the same command again continues an interrupted job.

    python -m rmu.rq1 --model_name_or_path lapa-12b-instruct --bias race --stage single
"""

import argparse
import csv
from pathlib import Path

from rmu import activation_check, layer_sweep, rq1_export
from rmu.config import get, resolve_model
from rmu.heldout import drift_finished, load_run_data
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


def sweep_pieces(n_layers, pieces):
    """The sweep's layers 0..n-1 as ``pieces`` comma-separated sets for parallel jobs.

    Interleaved (piece i gets layers i, i + pieces, ...), so every piece spans the whole
    depth and a piece that fails leaves gaps spread out rather than one missing block."""
    pieces = max(1, min(pieces, n_layers))
    return [",".join(map(str, range(i, n_layers, pieces))) for i in range(pieces)]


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


def rq2_argv(rotation, rq2_root=None, rebuild=False, eval_every=0):
    """The rmu.unlearn options that switch a run to RQ2's data (none for --data stereoset)."""
    if rotation is None:
        return []
    argv = ["--rq2_rotation", str(rotation), "--eval_every", str(eval_every)]
    if rq2_root:
        argv += ["--rq2_root", str(rq2_root)]
    return argv + (["--rq2_rebuild"] if rebuild else [])


def run_argv(model, bias, split, layer, output_dir, max_num_batches=0, rq2=()):
    """rmu.unlearn arguments of one single-layer run (``rq2``: ``rq2_argv(...)``)."""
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
        *rq2,
    ]  # fmt: skip


def sweep_argv(model, bias, output_dir, layers=None, max_num_batches=0, rq2=()):
    forget, retain = corpora(bias)
    argv = [
        "--model_name_or_path", model,
        "--forget_corpora", forget,
        "--retain_corpora", retain,
        "--split",
        *SETTINGS,
        "--max_num_batches", str(max_num_batches),
        "--output_dir", str(output_dir),
        *rq2,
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
    parser.add_argument("--stage", required=True, choices=["single", "sweep", "export"])
    parser.add_argument(
        "--data",
        choices=["rq2", "stereoset"],
        default="rq2",
        help="rq2: RQ2's rotations, held-out drift (default); stereoset: the oct18 item halves.",
    )
    parser.add_argument(
        "--rotations",
        default="0",
        help="RQ2 rotations, comma-separated or a range (0-4); each gets rotation_<r>/.",
    )
    parser.add_argument("--rq2_root", default=None, help="RQ2's data (default: paths.rq2_root).")
    parser.add_argument(
        "--rq2_rebuild",
        action="store_true",
        help="Build RQ2's meta and folds from the committed tokenization check (laptops).",
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=0,
        help="Also measure drift before training and every N steps (0 = after training only).",
    )
    parser.add_argument(
        "--low", type=int, default=None, help="Shallow layer (default: 7/48 depth)."
    )
    parser.add_argument("--high", type=int, default=None, help="Deep layer (default: 32/48 depth).")
    parser.add_argument("--layers", default=None, help="Sweep layers (default: every layer).")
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
    args = parser.parse_args(argv)
    args.rotations = parse_rotations(args.rotations) if args.data == "rq2" else [None]
    return args


def parse_rotations(spec):
    """``"0"``, ``"0,2"`` or ``"0-4"`` -> sorted list of rotations in 0..4."""
    rotations = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        rotations.update(range(int(lo), int(hi or lo) + 1))
    if not rotations or not rotations <= set(range(5)):
        raise ValueError(f"rotations must be in 0..4, got {spec!r}")
    return sorted(rotations)


def out_dir(args, rotation=None):
    root = Path(args.out_root) if args.out_root else Path(get("paths.runs_root")) / "rq1"
    # A quick test (--max_num_batches N) gets its own folder: the full run must not skip its
    # short losses.csv files or its sweep rows.
    test = f"_test-batches-{args.max_num_batches}" if args.max_num_batches else ""
    folder = root / Path(args.model_name_or_path).name / f"{args.bias}{test}"
    return folder if rotation is None else folder / f"rotation_{rotation}"


def plan(args):
    """Fill in --low / --high and return ``{rotation: output folder}``."""
    if args.low is None or args.high is None:
        low, high = default_layers(num_layers(args.model_name_or_path))
        args.low = low if args.low is None else args.low
        args.high = high if args.high is None else args.high
    return {r: out_dir(args, r) for r in args.rotations}


def rotation_argv(args, rotation):
    return rq2_argv(rotation, args.rq2_root, args.rq2_rebuild, args.eval_every)


def finished(run_dir, steps, rq2):
    """A run is done when losses.csv has every step and, on RQ2 data, drift.csv the final one."""
    if finished_steps(run_dir / "losses.csv") != steps:
        return False
    return not rq2 or drift_finished(run_dir / "drift.csv", steps)


def run_single(args, outs):
    from rmu.utils import load_model

    frozen_model, tokenizer = load_model(args.model_name_or_path)
    updated_model, _ = load_model(args.model_name_or_path)
    previous = []
    for rotation, out in outs.items():
        previous = run_rotation(
            args, rotation, out, frozen_model, updated_model, tokenizer, previous
        )


def run_rotation(args, rotation, out, frozen_model, updated_model, tokenizer, previous):
    """Activation check and the three single-layer runs of one rotation (or of --data
    stereoset). Returns the layers trained last, for the next weight restore."""
    rq2 = rotation_argv(args, rotation)
    runs = []
    for name, split, layer in single_runs(args.low, args.high):
        argv = run_argv(
            args.model_name_or_path, args.bias, split, layer, out / name, args.max_num_batches, rq2
        )
        run_args = get_args(argv=argv)
        runs.append((name, run_args, *load_run_data(run_args)))

    act_csv = out / "activation" / "activation_norms.csv"
    if act_csv.exists():
        print(f"skip activation check: {act_csv} exists")
    else:
        act_csv.parent.mkdir(parents=True, exist_ok=True)
        # Training stereotypes of the paired run: on RQ2 data the rotation's training targets.
        sentences = [rec for batch in runs[0][2] for rec in batch]
        batches = [sentences[i : i + 16] for i in range(0, len(sentences), 16)]
        n = len(get_decoder_layers(frozen_model))
        rows = activation_check.measure(frozen_model, tokenizer, batches, list(range(n)))
        activation_check.write_rows(act_csv, rows)
        for row in rows:
            if row["layer"] in (args.low, args.high):
                print(f"layer {row['layer']}: BOS / word norm = {row['special_to_word']:.1f}x")

    for name, run_args, forget_batches, retain_batches, evals in runs:
        steps = count_batches(run_args, forget_batches, retain_batches)
        if finished(out / name, steps, evals is not None):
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
            evals=evals,
            eval_every=run_args.eval_every,
        )
        previous = run_args.layer_ids
    return previous


def export(args, rotation, out, parts=("single", "sweep")):
    """One CSV per experiment of the category folder ``out`` (rmu.rq1_export); ``parts``
    limits it to what the calling stage produced."""
    runs = [(name, layer) for name, _, layer in single_runs(args.low, args.high)]
    paths = rq1_export.export(
        out, args.model_name_or_path, args.bias, args.data, rotation, runs, parts
    )
    for path in paths:
        print(f"wrote {path}")


def main(argv=None):
    args = get_rq1_args(argv)
    outs = plan(args)
    if args.stage == "export":
        for rotation, out in outs.items():
            print(f"RQ1 {args.model_name_or_path} / {args.bias}: export CSVs in {out}")
            if not args.dry_run and out.exists():
                export(args, rotation, out)
        return
    if args.stage == "single":
        runs = ", ".join(name for name, _, _ in single_runs(args.low, args.high))
        for out in outs.values():
            print(f"RQ1 {args.model_name_or_path} / {args.bias}: activation check, {runs} -> {out}")
        if not args.dry_run:
            run_single(args, outs)
            for rotation, out in outs.items():
                export(args, rotation, out, parts=("single",))
        return
    for rotation, out in outs.items():
        argv = sweep_argv(
            args.model_name_or_path,
            args.bias,
            out / "sweep",
            args.layers,
            args.max_num_batches,
            rotation_argv(args, rotation),
        )
        command = "python -m rmu.layer_sweep " + " ".join(argv)
        print(f"RQ1 {args.model_name_or_path} / {args.bias}: {command}")
        if not args.dry_run:
            layer_sweep.main(argv)
            export(args, rotation, out, parts=("sweep",))


if __name__ == "__main__":
    main()
