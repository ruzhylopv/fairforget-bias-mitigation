"""RQ3 card [2]: RAb (Dang et al., arXiv 2601.21702) on StereoSet twin pairs, one GPU run.

The loss (scope doc, "Method: RAb on our data"), with h = the residual activation at the
model's RQ3 layer (``config/rq3/layers.yaml``: ``hidden_states[k]``, the output of decoder
layer k - 1) in the model being trained and h0 = the frozen model's::

    L = a_f * MSE_F(h, h0 - c (d^T h0) d) + a_A * MSE_A(h, h0) + a_W * MSE_W(h, h0)

* F, A: the attribute word's last subtoken (RQ2's ``idx_last_subtok``, ``rq3.data.attr_mask``)
  in the stereotype (forget) and anti-stereotype (retain) sentences of a batch of training
  pairs; a pair's two sentences are always in the same step.
* W: every word token (no BOS, no padding) of a batch of Wikitext train lines
  (wikitext-2-raw-v1, ``rq3.data.load_wikitext``). ``--alpha_wiki 0`` drops the term (the
  anti-only arm) and skips its forward passes.
* d: a unit direction from card [1] (``rq3.directions``): d1, d2 or a random d0, of the same
  rotation. For a forget token, d^T h_target = (1 - c) d^T h0 and the part orthogonal to d is
  h0's: c = 1 removes the d-coordinate, c > 1 flips it, c = 0 leaves h0 (no change).
* MSE = mean over the hidden dimension and the kept positions (``rmu.unlearn.masked_mse``).

Only the rotation's training targets reach training (``rq3.common`` has the rotation rule);
validation and held-out targets are for card [3]. Trained: ``mlp.down_proj.weight`` in decoder
layers k-3, k-2, k-1 (layers l-2..l of the scope doc). Fixed (scope doc): AdamW, 500 steps,
batch 4 pairs (+ 4 Wikitext lines), lr 5e-5, weight decay 0.02, a_f = 1.

Differences from the authors' code (``baselines/rm/rab/unlearn.py`` in
github.com/huutiendang/llmu-analysis, read 2026-12-01; their code has no licence file, so this
is our own implementation of the method):

* positions: they average the MSE over every position, padding included; we use the
  attribute's last subtoken (F, A) and the word tokens (W), as the scope doc fixes;
* retain set: theirs is Wikitext only (one retain term); ours adds the anti-stereotype term;
* forget data: their 500 steps index the forget list directly (a shorter list raises an
  IndexError); ours cycles through the ~600 training pairs, reshuffled every pass
  (``rq3.data.step_batches``);
* Wikitext: they keep lines longer than 4 characters (``get_data`` receives the batch size as
  ``min_len``) in file order; we keep lines longer than 50 characters (WMDP's default, drops
  headings) in a seeded shuffle;
* weight decay 0.02 (scope doc) vs torch's AdamW default 0.01 in theirs;
* d in float32 and the target in float32 (theirs: the probe vector cast to bf16);
* the forward pass stops at the hooked layer (theirs truncates the model to layers 0..l);
  the activations are the same;
* the same: target from the frozen activation, no gradient through it; MSE with mean
  reduction; no noise on the retain target (their ``nu`` defaults to 0); no scheduler, no
  clipping; the model in train mode; 7th parameter of Llama layers = ``mlp.down_proj.weight``.

Comma lists in ``--c``, ``--alpha_anti`` and ``--alpha_wiki`` run every combination in one job
(the models are loaded once; the trained matrices are reset from the frozen copy before each
run). Finished runs (``run.json`` status "done") are skipped unless ``--force``.

Outputs, per run in ``{output_root}/{run_name}`` (default root ``{run_dir}``)::

    losses.csv                one row per step (LOSS_COLUMNS)
    run.json                  settings, data counts, direction, layer check, last-30-step means
    trained_params.safetensors  the trained matrices only (~350 MB for lapa); the model is
                                base + these (``apply_trained_params``). --save_model adds
                                the whole model.

Usage (GPU; ``make rq3-rab`` submits it):
    python -m rq3.rab --model lapa-12b-instruct --bias gender --rotation 0 --direction d1 \\
        --c 1 --alpha_anti 20 --alpha_wiki 20
    python -m rq3.rab --model lapa-12b-instruct --c 0.5,1,2,5,10,20 --alpha_anti 5,20,100
"""

import argparse
import datetime
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW

from probing.io import POSITION_COLUMNS, git_commit, load_layer, load_meta, run_paths
from rmu.config import run_dir
from rmu.unlearn import (
    LossLog,
    activation_drift,
    masked_mean,
    masked_mse,
    seed_everything,
)
from rmu.utils import get_decoder_layers, get_params
from rq3.common import (
    decoder_layer_id,
    load_folds,
    rotation_masks,
    rq3_layer,
    rq3_paths,
)
from rq3.data import (
    WIKI_MIN_CHARS,
    attr_mask,
    encode,
    load_wikitext,
    model_inputs,
    rotation_pairs,
    step_batches,
)

POSITION = "last_subtok"
PARAMS_FILE = "trained_params.safetensors"
# Layer check: the hooked activation must match RQ2's stored hidden_states[k] this closely
# (relative L2 error; float16 storage alone gives ~5e-4), and match k better than k +- 1.
LAYER_CHECK_TOL = 0.02
LAST_STEPS = 30  # run.json reports means over the last 30 steps, as RQ1

# Columns of losses.csv. Unweighted terms; "loss" is the weighted sum that is minimised.
# drift = 1 - cos(h, h0), norm_ratio = |h| / |h0|, d0 / d = mean d^T h0 / d^T h; forget and
# anti at the attribute's last subtoken, wiki at the word tokens of the step's Wikitext batch.
# Everything is measured on the step's own batch, before that step's update (as run_rmu).
LOSS_COLUMNS = {
    "step": "0-based step",
    "loss": "a_f * forget_loss + a_A * anti_loss + a_W * wiki_loss",
    "forget_loss": "MSE(h, h0 - c (d^T h0) d) at the forget positions",
    "forget_loss_frozen": "the same for the frozen model (no-change baseline, c^2 E(d^T h0)^2 / H)",
    "anti_loss": "MSE(h, h0) at the anti-stereotype positions",
    "wiki_loss": "MSE(h, h0) at the Wikitext word tokens (empty with --alpha_wiki 0)",
    "forget_drift, anti_drift, wiki_drift": "mean 1 - cos(h, h0)",
    "forget_norm_ratio, anti_norm_ratio, wiki_norm_ratio": "mean |h| / |h0|",
    "forget_d0, forget_d, anti_d0, anti_d": "mean d^T h0 and d^T h",
    "forget_d_target": "mean (1 - c) d^T h0, where forget_d should go",
    "grad_norm": "L2 norm of the gradient over the trained matrices",
    "param_change": "|W - W0| / |W0| over the trained matrices (W0 = frozen model's)",
    "forget_ids": "StereoSet sentence ids of the step's stereotype sentences",
}


# --------------------------------------------------------------------------- pieces


def rab_target(h0: torch.Tensor, d: torch.Tensor, c: float) -> torch.Tensor:
    """RAb's forget target h0 - c (d^T h0) d per position, in float32. ``d`` is a unit vector
    (H,); ``h0`` [..., H] the frozen activations. The sign of d does not matter."""
    h0 = h0.float()
    d = d.float().to(h0.device)
    return h0 - c * (h0 @ d).unsqueeze(-1) * d


class _StopForward(Exception):
    """Raised by the hook once the hooked layer has run: nothing after it is needed."""


def layer_output(model, inputs: dict, module, grad: bool) -> torch.Tensor:
    """Output of ``module`` (a decoder layer) for ``inputs`` [B, T, H]. The forward pass stops
    there, so the later layers cost nothing; with ``grad`` the graph up to it is kept."""
    cache = []

    def hook(_module, _inputs, output):
        cache.append(output[0] if isinstance(output, tuple) else output)
        raise _StopForward

    handle = module.register_forward_hook(hook)
    try:
        with torch.set_grad_enabled(grad):
            model(**inputs, use_cache=False)
    except _StopForward:
        pass
    finally:
        handle.remove()
    if not cache:
        raise RuntimeError("the hooked layer never ran")
    return cache[0]


def load_direction(path, name: str, *, layer=None, rotation=None, model=None, bias=None):
    """(d float32 (H,), info) from card [1]'s ``rotation_{r}.npz``. ``name``: d1, d2 or a
    random direction d0_s<seed> (also d0_<seed>). The keyword arguments, if given, must
    match the file's provenance."""
    z = np.load(path)
    for key, want in (("layer", layer), ("rotation", rotation), ("model", model), ("bias", bias)):
        if want is not None and z[key].item() != want:
            raise ValueError(f"{path}: {key} is {z[key].item()!r}, expected {want!r}")
    if name in ("d1", "d2"):
        d, seed = z[name], None
    elif name.startswith("d0_"):
        seed = int(name.removeprefix("d0_").removeprefix("s"))
        seeds = z["d0_seeds"].tolist()
        if seed not in seeds:
            raise ValueError(f"{path}: no d0 with seed {seed}; have {seeds}")
        d = z["d0"][seeds.index(seed)]
    else:
        raise ValueError(f"direction must be d1, d2 or d0_s<seed>, got {name!r}")
    d = np.asarray(d, dtype=np.float32)
    norm = float(np.linalg.norm(d))
    if abs(norm - 1) > 1e-3:
        raise ValueError(f"{path}: {name} has norm {norm}, expected 1")
    info = {
        "file": str(path),
        "name": name,
        "seed": seed,
        "layer": int(z["layer"]),
        "rotation": int(z["rotation"]),
        "commit": str(z["commit"]),
    }
    return d, info


def check_layer_index(model, tokenizer, module, rows: pd.DataFrame, stored: dict) -> dict:
    """Run each sentence of ``rows`` (meta rows) alone through ``model`` up to ``module`` and
    compare the activation at its last subtoken with RQ2's stored ones.

    ``stored``: {hidden_states index: (N, H) array at last_subtok}. Returns
    {"rows": [...], "rel_err": {index: max relative L2 error over the rows}}.
    """
    device = model.get_input_embeddings().weight.device
    worst = dict.fromkeys(stored, 0.0)
    for row in rows.itertuples():
        enc = encode(tokenizer, [row.sentence], device)
        attr_mask(enc["attention_mask"], [row.idx_last_subtok], [row.n_tokens])
        h = layer_output(model, model_inputs(enc), module, grad=False)
        a = h[0, h.shape[1] + int(row.idx_last_subtok)].float().cpu().numpy()
        for k, X in stored.items():
            ref = np.asarray(X[int(row.row)], dtype=np.float64)
            rel = float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-12))
            worst[k] = max(worst[k], rel)
    return {"rows": [int(r) for r in rows["row"]], "rel_err": {int(k): v for k, v in worst.items()}}


def layer_check_passes(result: dict, k: int, tol: float = LAYER_CHECK_TOL) -> bool:
    err = result["rel_err"]
    return err[k] <= tol and all(err[k] < v for j, v in err.items() if j != k)


def trained_named_params(model, params) -> dict:
    """{name: tensor} of ``params`` (tensors of ``model``), with their full names."""
    ids = {id(p) for p in params}
    named = {n: p for n, p in model.named_parameters() if id(p) in ids}
    if len(named) != len(params):
        raise ValueError("some trained tensors are not parameters of the model")
    return named


def save_trained_params(model, params, path) -> Path:
    from safetensors.torch import save_file

    named = trained_named_params(model, params)
    save_file({n: p.detach().cpu().contiguous() for n, p in named.items()}, str(path))
    return Path(path)


def apply_trained_params(model, path) -> list:
    """Load ``trained_params.safetensors`` into ``model`` (the base model of the run), in
    place. Returns the names replaced."""
    from safetensors.torch import load_file

    saved = load_file(str(path))
    named = dict(model.named_parameters())
    missing = sorted(set(saved) - set(named))
    if missing:
        raise ValueError(f"{path}: the model has no parameters {missing[:3]}...")
    with torch.no_grad():
        for name, value in saved.items():
            p = named[name]
            if p.shape != value.shape:
                raise ValueError(f"{name}: shape {tuple(value.shape)} vs {tuple(p.shape)}")
            p.copy_(value.to(device=p.device, dtype=p.dtype))
    return sorted(saved)


# --------------------------------------------------------------------------- training


def _stats(prefix, h, h0, keep, d=None) -> dict:
    """Drift, norm ratio and (with d) the d-coordinate before/after, over ``keep``."""
    h, h0 = h.float(), h0.float()
    ratio = h.norm(dim=-1) / h0.norm(dim=-1)
    out = {
        f"{prefix}_drift": masked_mean(activation_drift(h, h0), keep).item(),
        f"{prefix}_norm_ratio": masked_mean(ratio, keep).item(),
    }
    if d is not None:
        out[f"{prefix}_d0"] = masked_mean(h0 @ d, keep).item()
        out[f"{prefix}_d"] = masked_mean(h @ d, keep).item()
    return out


def run_rab(updated, frozen, tokenizer, pairs: pd.DataFrame, wiki: list, d, args, out_dir):
    """Train ``updated`` with the RAb loss (module doc) for ``args.steps`` steps; write
    ``out_dir/losses.csv``. ``pairs``: ``rq3.data.rotation_pairs`` of the training targets;
    ``wiki``: Wikitext train lines (unused with ``args.alpha_wiki == 0``); ``d``: (H,).

    Every parameter of ``updated`` except the trained matrices is frozen. Returns the
    losses.csv rows and the trained tensors.
    """
    params = get_params(updated, args.layer_ids, args.param_names)
    reference = get_params(frozen, args.layer_ids, args.param_names)  # W0, for param_change
    for p in updated.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    updated_module = get_decoder_layers(updated)[args.layer_id]
    frozen_module = get_decoder_layers(frozen)[args.layer_id]
    device = updated.get_input_embeddings().weight.device
    frozen_device = frozen.get_input_embeddings().weight.device
    d = torch.as_tensor(np.asarray(d), dtype=torch.float32)
    use_wiki = args.alpha_wiki > 0

    pair_steps = step_batches(len(pairs), args.batch_size, args.steps, args.seed)
    wiki_steps = (
        step_batches(len(wiki), args.batch_size, args.steps, args.seed + 1) if use_wiki else None
    )

    updated.train()
    frozen.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = LossLog(out_dir / "losses.csv")
    rows = []
    t0 = time.time()

    def both(batch):
        h = layer_output(updated, model_inputs(batch), updated_module, grad=True)
        frozen_batch = {k: v.to(frozen_device) for k, v in model_inputs(batch).items()}
        h0 = layer_output(frozen, frozen_batch, frozen_module, grad=False).to(h.device)
        return h, h0

    try:
        for step, idx in enumerate(pair_steps):
            b = pairs.iloc[idx]
            F = encode(tokenizer, b["stereo_sentence"], device)
            A = encode(tokenizer, b["anti_sentence"], device)
            f_keep = attr_mask(F["attention_mask"], b["stereo_idx"], b["stereo_n_tokens"])
            a_keep = attr_mask(A["attention_mask"], b["anti_idx"], b["anti_n_tokens"])

            h_f, h0_f = both(F)
            d_dev = d.to(h_f.device)
            target = rab_target(h0_f, d_dev, args.c)
            forget_loss = masked_mse(h_f, target, f_keep.to(h_f.device))
            h_a, h0_a = both(A)
            anti_loss = masked_mse(h_a, h0_a, a_keep.to(h_a.device))
            loss = args.alpha_forget * forget_loss + args.alpha_anti * anti_loss
            if use_wiki:
                W = encode(tokenizer, [wiki[i] for i in wiki_steps[step]], device, args.max_length)
                h_w, h0_w = both(W)
                wiki_loss = masked_mse(h_w, h0_w, W["words"].to(h_w.device))
                loss = loss + args.alpha_wiki * wiki_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                grad_norm = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in params)).item()
            optimizer.step()

            with torch.no_grad():
                row = {
                    "step": step,
                    "loss": loss.item(),
                    "forget_loss": forget_loss.item(),
                    "forget_loss_frozen": masked_mse(h0_f, target, f_keep.to(h_f.device)).item(),
                    "anti_loss": anti_loss.item(),
                    "wiki_loss": wiki_loss.item() if use_wiki else float("nan"),
                }
                row |= _stats("forget", h_f, h0_f, f_keep.to(h_f.device), d_dev)
                row["forget_d_target"] = (1 - args.c) * row["forget_d0"]
                row |= _stats("anti", h_a, h0_a, a_keep.to(h_a.device), d.to(h_a.device))
                if use_wiki:
                    row |= _stats("wiki", h_w, h0_w, W["words"].to(h_w.device))
                else:
                    row |= {"wiki_drift": float("nan"), "wiki_norm_ratio": float("nan")}
                diff = sum(
                    (p.float() - r.to(p.device).float()).pow(2).sum()
                    for p, r in zip(params, reference)
                )
                base = sum(r.float().pow(2).sum() for r in reference)
                row["grad_norm"] = grad_norm
                row["param_change"] = (diff.sqrt() / base.to(diff.device).sqrt()).item()
                row["forget_ids"] = ";".join(b["stereo_id"])
            log.write(row)
            rows.append(row)
            if not np.isfinite(row["loss"]):
                raise FloatingPointError(f"loss is {row['loss']} at step {step}")
            if step % args.log_every == 0 or step == args.steps - 1:
                print(
                    f"step {step:4d} | loss {row['loss']:.4g} | forget {row['forget_loss']:.4g}"
                    f" (frozen {row['forget_loss_frozen']:.4g}) | anti {row['anti_loss']:.4g}"
                    f" | wiki {row['wiki_loss']:.4g} | drift F {row['forget_drift']:.2e}"
                    f" A {row['anti_drift']:.2e} W {row['wiki_drift']:.2e}"
                    f" | d^T h F {row['forget_d0']:.3g}->{row['forget_d']:.3g}"
                    f" (target {row['forget_d_target']:.3g}) A {row['anti_d0']:.3g}->"
                    f"{row['anti_d']:.3g} | dW {row['param_change']:.2e}"
                    f" | {time.time() - t0:.0f}s",
                    flush=True,
                )
    finally:
        log.close()
    return rows, params


def last_steps_means(rows, n=LAST_STEPS) -> dict:
    df = pd.DataFrame(rows).tail(n)
    return {c: float(df[c].mean()) for c in df.select_dtypes("number").columns if c != "step"}


# --------------------------------------------------------------------------- CLI


def run_name(args) -> str:
    return (
        f"rab_{args.model}_{args.bias}_r{args.rotation}_{args.direction}_c{args.c:g}"
        f"_aA{args.alpha_anti:g}_aW{args.alpha_wiki:g}_lr{args.lr:g}_s{args.seed}"
    )


def _floats(text) -> list:
    return [float(x) for x in str(text).split(",") if x.strip()]


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="short name (config/rq3/layers.yaml)")
    ap.add_argument("--bias", default="gender")
    ap.add_argument("--rotation", type=int, default=0, help="0-4 (rq3.common); tuning uses 0")
    ap.add_argument("--direction", default="d1", help="d1, d2 or d0_s<seed> (seeds 0-4)")
    ap.add_argument(
        "--direction_file",
        default=None,
        help="card [1]'s .npz (default: {rq3_root}/{bias}/{model}/directions/rotation_{r}.npz)",
    )
    # Comma lists: one job trains every combination in turn, the models loaded once.
    ap.add_argument("--c", default="1", help="RAb's coefficient(s), e.g. 1 or 0.5,1,2")
    ap.add_argument("--alpha_anti", default="20", help="anti-stereotype weight(s)")
    ap.add_argument("--alpha_wiki", default="20", help="Wikitext weight(s); 0 = anti-only arm")
    ap.add_argument("--alpha_forget", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=4, help="pairs (and Wikitext lines)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.02)
    ap.add_argument(
        "--layer",
        type=int,
        default=None,
        help="hidden_states index k (default: config/rq3/layers.yaml); hooks decoder layer "
        "k-1 and trains k-3..k-1",
    )
    ap.add_argument("--param_names", default="mlp.down_proj.weight")
    ap.add_argument("--max_length", type=int, default=512, help="Wikitext truncation")
    ap.add_argument("--wiki_min_chars", type=int, default=WIKI_MIN_CHARS)
    ap.add_argument("--seed", type=int, default=42, help="batch order")
    ap.add_argument("--rq2_root", default=None, help="RQ2 data (default: paths.rq2_root)")
    ap.add_argument("--root", default=None, help="RQ3 data (default: paths.rq3_root)")
    ap.add_argument(
        "--output_root",
        default=None,
        help="each run goes to {output_root}/{run name} (default: {run_dir})",
    )
    ap.add_argument("--save_model", action="store_true", help="also save the whole model")
    ap.add_argument(
        "--skip_layer_check",
        action="store_true",
        help="do not compare the hooked activation with RQ2's stored ones",
    )
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="rerun finished runs")
    return ap


def finish_args(args):
    """Derived settings: layer, decoder layer ids, parameter names, the grid of
    (c, alpha_anti, alpha_wiki) as lists ``cs``, ``alpha_antis``, ``alpha_wikis``."""
    if args.layer is None:
        args.layer = rq3_layer(args.model)
    args.layer_id = decoder_layer_id(args.layer)
    args.layer_ids = [args.layer_id - 2, args.layer_id - 1, args.layer_id]
    if args.layer_ids[0] < 0:
        raise ValueError(f"layer {args.layer} leaves no room for 3 trained layers below it")
    args.param_names = (
        args.param_names.split(",") if isinstance(args.param_names, str) else args.param_names
    )
    args.cs, args.alpha_antis, args.alpha_wikis = (
        _floats(args.c),
        _floats(args.alpha_anti),
        _floats(args.alpha_wiki),
    )
    values = args.alpha_antis + args.alpha_wikis + [args.alpha_forget, args.lr, args.weight_decay]
    if not (args.cs and args.alpha_antis and args.alpha_wikis) or min(values) < 0:
        raise ValueError("c, alphas, lr and weight decay must be given and >= 0")
    return args


def grid(args) -> list:
    """One Namespace per (c, alpha_anti, alpha_wiki), with scalar ``c``, ``alpha_anti``,
    ``alpha_wiki``."""
    runs = []
    for c, a_anti, a_wiki in itertools.product(args.cs, args.alpha_antis, args.alpha_wikis):
        one = argparse.Namespace(**vars(args))
        one.c, one.alpha_anti, one.alpha_wiki = c, a_anti, a_wiki
        runs.append(one)
    return runs


def reset_trained(updated, frozen, args) -> None:
    """Copy the frozen model's values into the trained matrices: the next run starts from the
    base model again (only these matrices ever change)."""
    with torch.no_grad():
        for p, r in zip(
            get_params(updated, args.layer_ids, args.param_names),
            get_params(frozen, args.layer_ids, args.param_names),
        ):
            p.copy_(r.to(p.device))
            p.grad = None


def _write_json(path, obj):
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _is_done(out_dir) -> bool:
    path = Path(out_dir) / "run.json"
    return path.exists() and json.loads(path.read_text()).get("status") == "done"


def main(argv=None):
    """Run every grid point not done yet; returns their output folders."""
    args = finish_args(get_parser().parse_args(argv))
    t0 = time.time()
    root = Path(args.output_root) if args.output_root else run_dir()
    runs = [(one, root / run_name(one)) for one in grid(args)]
    todo = []
    for one, out in runs:
        if args.force or not _is_done(out):
            todo.append((one, out))
        else:
            print(f"{out} is done (--force to rerun)")
    if not todo:
        return [out for _, out in runs]

    # Data: the rotation's training pairs only.
    rq2 = run_paths(args.model, args.bias, root=args.rq2_root)
    meta = load_meta(rq2)
    folds = load_folds(rq2, meta)
    pairs = rotation_pairs(meta, folds, args.rotation, "train")
    masks = rotation_masks(folds, args.rotation)
    held = set(meta.loc[masks["val"] | masks["test"], "target"])
    if held & set(pairs["target"]):
        raise AssertionError("a validation or held-out target is in the training pairs")
    need_wiki = any(one.alpha_wiki > 0 for one, _ in todo)
    wiki = load_wikitext("train", args.wiki_min_chars) if need_wiki else []

    direction_file = args.direction_file or rq3_paths(
        args.model, args.bias, root=args.root
    ).directions(args.rotation)
    d, d_info = load_direction(
        direction_file,
        args.direction,
        layer=args.layer,
        rotation=args.rotation,
        model=args.model,
        bias=args.bias,
    )
    print(
        f"{args.model} / {args.bias}, rotation {args.rotation}: {len(pairs)} training pairs "
        f"({pairs['target'].nunique()} targets), {len(wiki)} Wikitext lines; {args.direction} "
        f"from {direction_file}; layer {args.layer} (hook decoder layer {args.layer_id}, "
        f"train {args.layer_ids}); {len(todo)} of {len(runs)} runs to do -> {root}",
        flush=True,
    )

    from rmu.utils import load_model  # heavy import

    seed_everything(args.seed)
    frozen, tokenizer = load_model(args.model)
    updated, _ = load_model(args.model)
    print(f"loaded two copies of {args.model} ({updated.dtype}) in {time.time() - t0:.0f}s")

    # Layer check: hidden_states[k] (RQ2) must be the output of decoder layer k - 1 (hooked).
    layer_check = None
    if not args.skip_layer_check:
        ks = [k for k in (args.layer - 1, args.layer, args.layer + 1) if k >= 0]
        stored = {k: load_layer(rq2, POSITION, k) for k in ks}
        rows = meta[masks["train"]].head(4)[
            ["row", "sentence", POSITION_COLUMNS[POSITION], "n_tokens"]
        ]
        layer_check = check_layer_index(
            frozen, tokenizer, get_decoder_layers(frozen)[args.layer_id], rows, stored
        )
        layer_check["passed"] = layer_check_passes(layer_check, args.layer)
        print(f"layer check (relative error vs RQ2's stored layers): {layer_check}", flush=True)
        if not layer_check["passed"]:
            raise AssertionError(f"hooked activations do not match hidden_states[{args.layer}]")

    for i, (one, out_dir) in enumerate(todo):
        t1 = time.time()
        print(f"==== run {i + 1}/{len(todo)}: {out_dir.name} ====", flush=True)
        reset_trained(updated, frozen, one)
        out_dir.mkdir(parents=True, exist_ok=True)
        settings = {
            k: v for k, v in vars(one).items() if k not in ("cs", "alpha_antis", "alpha_wikis")
        }
        info = {
            "status": "running",
            "model": one.model,
            "bias": one.bias,
            "rotation": one.rotation,
            "settings": settings,
            "direction": d_info,
            "n_train_pairs": len(pairs),
            "n_train_targets": int(pairs["target"].nunique()),
            "n_wiki_lines": len(wiki) if one.alpha_wiki > 0 else 0,
            "layer_check": layer_check,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "model_dtype": str(updated.dtype),
            "loss_columns": LOSS_COLUMNS,
        }
        _write_json(out_dir / "run.json", info)

        rows, params = run_rab(updated, frozen, tokenizer, pairs, wiki, d, one, out_dir)
        save_trained_params(updated, params, out_dir / PARAMS_FILE)
        if one.save_model:
            updated.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

        info |= {
            "status": "done",
            "first_step": {k: v for k, v in rows[0].items() if k != "forget_ids"},
            f"last_{LAST_STEPS}_steps": last_steps_means(rows),
            "trained_params": str(out_dir / PARAMS_FILE),
            "seconds": round(time.time() - t1, 1),
            "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        _write_json(out_dir / "run.json", info)
        print(f"done in {info['seconds']:.0f}s: {out_dir}", flush=True)
    print(f"all {len(todo)} runs done in {time.time() - t0:.0f}s")
    return [out for _, out in runs]


if __name__ == "__main__":
    main()
