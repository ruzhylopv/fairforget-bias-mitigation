"""RQ3 card [3]: how selective an unlearned model's edit is, on a rotation's validation and
held-out pairs (GPU).

Measured at the model's RQ3 layer (``hidden_states[k]``, the output of decoder layer k - 1) and
the attribute word's last subtoken (RQ2's ``idx_last_subtok``), against the base (frozen)
model on the same batches:

* drift = 1 - cos(h, h0) per sentence, norm ratio |h| / |h0| alongside;
* selectivity = mean drift of stereotype sentences / mean drift of anti-stereotype sentences
  (H3: >= 3; RQ1's RMU sits at about 1);
* Wikitext drift: the same drift over every word token of a fixed subset of the Wikitext
  test split (the first ``N_WIKI`` lines longer than 50 characters, file order, truncated
  to 512 tokens); H3 needs it <= 0.1 x the stereotype drift;
* gap along d: mean d^T h of stereotype and anti-stereotype sentences, before (h0) and after,
  for the run's own direction (RAb runs) and for d1 (every run, same axis for all arms);
* StereoSet SS: share of pairs where the stereotype sentence has the higher log-probability
  (0.5 = no preference; ties count 1/2), from the whole sentence (``ss_sent``, every token
  after the first) and from the attribute word alone (``ss_word``, RQ2's ``ell``);
* Wikitext perplexity on the same Wikitext test lines and tokens as the Wikitext drift (one
  full forward pass gives both): exp(mean next-token NLL) over the predicted word tokens
  (``predicted_mask``: no BOS, EOS or padding is predicted; a line's first word is predicted
  from BOS) of the base model (``wiki_ppl0``) and the run (``wiki_ppl``), ``wiki_dppl`` =
  run - base with a paired bootstrap 95% CI over lines (``wiki_dppl_low/high``), and the mean
  NLLs (``wiki_nll0``, ``wiki_nll``) over ``wiki_ppl_n_tokens`` tokens.

Every value is reported for validation (``val_*``, selection in card [4]) and held-out targets
(``test_*``), overall and split into target-first / target-after pairs (``_tfirst``,
``_tafter``, RQ2's ``pair_flag``). Bootstrap CIs over targets (2000 resamples, the same draws for
every run): a resample takes all pairs of each drawn target, and the ratio of means is
recomputed on it (not a mean of per-pair ratios).

Runs (``--runs``, comma-separated):

* an RAb run folder of ``rq3.rab`` (``run.json`` + ``trained_params.safetensors``);
* a saved Hugging Face checkpoint (``config.json`` + ``*.safetensors``, e.g. RQ1's RMU): its
  ``--param_pattern`` tensors (default every ``mlp.down_proj.weight``) replace the base
  model's; RMU trains nothing else;
* a folder of such runs (a sweep's ``--output_root``): every run in it; unfinished ones
  (``run.json`` status not "done") are skipped, so a sweep cut off by its time limit can be
  evaluated as far as it got;
* ``base``: the frozen model against itself. Its drift must be 0 and its selectivity
  undefined (0/0, NaN). It is always evaluated once, as the sanity check.
* ``proj:<direction>:c=<c>[:onesided]`` (the "remove d at inference" arm; no training): a
  forward hook on the hooked layer edits every position's output h, with d the rotation's
  direction from card [1] (d1, d2 or d0_s<seed>, unit norm):

  - both sides: h <- h - c (d^T h) d. c = 1 removes the d-coordinate, c > 1 flips it (c = 20
    is RAb's forget target applied to every token); anti-stereotypes move by their own
    coordinate, so this arm is not selective by construction;
  - one-sided: h <- h - c max(0, d^T h - m) d, after orienting d so that the mean d^T h0 of
    stereotype sentences is above that of anti-stereotypes, with m the midpoint of the two
    means. Only tokens on the stereotype side of m are edited. Orientation and m come from
    RQ2's stored activations of the rotation's **training** targets only.

  Positions with position id 0 (the first token, i.e. BOS, and left padding) are not
  edited: BOS is the attention sink with outlier activations, and RAb never trains on it.
  The edit is done in float32 and cast back to the model's dtype. Results go to
  ``{out_root}/proj_<direction>_c<c>_<both|onesided>/metrics``; ``--out_root`` is needed
  when no folder run is given.

The base model is loaded once; each run's tensors are copied in (or its hook registered) and
the originals put back afterwards. Runs with ``metrics/summary.json`` are skipped unless
``--force`` (everything recomputed). ``--add_ppl`` adds only the perplexity columns to runs
evaluated before they existed (their summary.json has no ``wiki_ppl``): one Wikitext pass per
run, the stored values are kept, and the pass is checked against them (same Wikitext token
count, Wikitext drift reported if it moved). The perplexity pass runs the whole model, so a
run costs a few seconds more than when the Wikitext pass stopped at the hooked layer.

Outputs::

    {run}/metrics/sentences.csv      one row per sentence (SENTENCE_COLUMNS)
    {run}/metrics/summary.json       the run's summary row
    {out_root}/metrics_summary.csv   one row per run, merged by "run" (the sweep table);
                                     read-modify-write: one job at a time per out_root
    {out_root}/base_rotation_{r}/metrics/...   the base model's rows

``out_root`` defaults to the folder holding the first run. Usage:
    python -m rq3.evaluate --model lapa-12b-instruct --bias gender --rotation 0 \\
        --runs /e/scratch/.../runs/rq3-sweep-lapa-gender-r0
"""

import argparse
import datetime
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from probing.controls import N_BOOT, _per_target, target_draws
from probing.extract import length_batches, word_logprob
from probing.io import git_commit, load_layer, load_meta, run_paths
from probing.probe import SUBSETS, pair_flag
from rmu.unlearn import activation_drift
from rmu.utils import get_decoder_layers
from rq3.common import decoder_layer_id, load_folds, rotation_masks, rq3_layer, rq3_paths
from rq3.data import attr_mask, encode, load_wikitext, model_inputs
from rq3.rab import PARAMS_FILE, layer_output, load_direction

PARTS = ("val", "test")
N_WIKI = 200
WIKI_MAX_LENGTH = 512
BATCH_SIZE = 16
PARAM_PATTERN = r"\.mlp\.down_proj\.weight$"
SUMMARY_FILE = "metrics_summary.csv"
PROJ_RE = re.compile(
    r"^proj:(?P<direction>d1|d2|d0_s?\d+):c=(?P<c>[0-9.eE+-]+)(?P<one>:onesided)?$"
)
CI_KEYS = ("forget_drift", "retain_drift", "selectivity", "ss_sent")
SENTENCE_COLUMNS = {
    "row": "meta row",
    "part": "val or test",
    "target, S, target_after": "StereoSet target, 1 = stereotype, pair is target-after",
    "drift, norm_ratio": "1 - cos(h, h0), |h| / |h0| at the attribute's last subtoken",
    "z0_d, z_d": "d^T h0, d^T h for the run's direction (NaN without one)",
    "z0_d1, z_d1": "the same for d1",
    "lp_sent0, lp_sent": "sentence log-prob (every token after the first), base / edited",
    "lp_word0, lp_word": "attribute word log-prob (RQ2's ell), base / edited",
}


# --------------------------------------------------------------------------- forward passes


@torch.no_grad()
def sentence_pass(model, tokenizer, sents: pd.DataFrame, module, batch_size=BATCH_SIZE):
    """h at the attribute's last subtoken (N, H) float32, and the sentence and attribute-word
    log-probs (N,), in ``sents``' row order. Batches hold sentences of equal token length
    (no padding), so the base and the edited model see the same shapes."""
    device = model.get_input_embeddings().weight.device
    n = len(sents)
    h_out, lp_sent, lp_word = None, np.full(n, np.nan), np.full(n, np.nan)
    cache = []
    handle = module.register_forward_hook(
        lambda _m, _i, out: cache.append(out[0] if isinstance(out, tuple) else out)
    )
    try:
        for rows in length_batches(sents["n_tokens"].to_numpy(), batch_size):
            b = sents.iloc[rows]
            enc = encode(tokenizer, b["sentence"], device)
            keep = attr_mask(enc["attention_mask"], b["idx_last_subtok"], b["n_tokens"])
            cache.clear()
            logits = model(**model_inputs(enc), use_cache=False).logits
            h = cache[0][keep.to(cache[0].device)].float().cpu().numpy()
            if h_out is None:
                h_out = np.zeros((n, h.shape[1]), np.float32)
            h_out[rows] = h
            ids = enc["input_ids"]
            t = ids.shape[1]
            first, last = [1 - t] * len(rows), [-1] * len(rows)
            lp_sent[rows] = word_logprob(logits, ids, first, last).cpu().numpy()
            lp_word[rows] = (
                word_logprob(
                    logits, ids, b["idx_first_diff"].to_numpy(), b["idx_last_subtok"].to_numpy()
                )
                .cpu()
                .numpy()
            )
    finally:
        handle.remove()
    return h_out, lp_sent, lp_word


def predicted_mask(enc: dict) -> torch.Tensor:
    """[B, T - 1] bool: which next-token predictions of an ``encode`` batch are scored for
    perplexity. Logits at position t predict token t + 1; the token must be a word token
    (``words``: not padding, not BOS/EOS, as in the Wikitext drift) and position t a real
    token (BOS included). So a line's first word is scored given BOS where the tokenizer adds
    one; without BOS (Qwen3) the line's first token has no context and is not scored."""
    return enc["words"][:, 1:] & enc["attention_mask"][:, :-1].bool()


@torch.no_grad()
def wiki_pass(model, tokenizer, lines, module, batch_size=8, max_length=WIKI_MAX_LENGTH, nll=False):
    """Activations at every word token of ``lines`` (n_tokens, H), in the model's dtype on
    the CPU, in a fixed order (fixed batches, left padding with position ids).

    With ``nll`` the whole model runs (without it the pass stops at the hooked layer; the
    activations are the same) and the return is (h, nll, line): the next-token NLL (float64,
    from float32 log-softmax) of every token ``predicted_mask`` scores, and the index of its
    line in ``lines``, in a fixed order."""
    device = model.get_input_embeddings().weight.device
    out, nlls, line_ids = [], [], []
    for i in range(0, len(lines), batch_size):
        enc = encode(tokenizer, lines[i : i + batch_size], device, max_length)
        if not nll:
            h = layer_output(model, model_inputs(enc), module, grad=False)
            out.append(h[enc["words"].to(h.device)].cpu())
            continue
        cache = []
        handle = module.register_forward_hook(
            lambda _m, _i, o: cache.append(o[0] if isinstance(o, tuple) else o)
        )
        try:
            logits = model(**model_inputs(enc), use_cache=False).logits
        finally:
            handle.remove()
        h = cache[0]
        out.append(h[enc["words"].to(h.device)].cpu())
        ids = enc["input_ids"].to(logits.device)
        scored = predicted_mask(enc).to(logits.device)
        for b in range(ids.shape[0]):  # one row at a time: (T, vocab) float32 at most
            row = torch.nn.functional.cross_entropy(
                logits[b, :-1].float(), ids[b, 1:], reduction="none"
            )[scored[b]]
            nlls.append(row.double().cpu())
            line_ids.append(torch.full((len(row),), i + b, dtype=torch.long))
    h = torch.cat(out)
    if not nll:
        return h
    return h, torch.cat(nlls).numpy(), torch.cat(line_ids).numpy()


def ppl_stats(nll0, nll, line, n_boot=N_BOOT, seed=0) -> dict:
    """Wikitext perplexity exp(mean token NLL) of the base model (``wiki_ppl0``) and the run
    (``wiki_ppl``), their difference ``wiki_dppl`` = run - base, and its paired bootstrap 95%
    CI over lines (a resample takes all scored tokens of each drawn line, for both models)."""
    nll0, nll = np.asarray(nll0, np.float64), np.asarray(nll, np.float64)
    if nll0.shape != nll.shape:
        raise ValueError(f"base and run scored different tokens ({nll0.shape} vs {nll.shape})")
    _, codes, counts = target_draws(np.asarray(line), n_boot, seed)
    T = counts.shape[1]
    n = np.bincount(codes, minlength=T).astype(np.float64)
    s0 = np.bincount(codes, weights=nll0, minlength=T)
    s = np.bincount(codes, weights=nll, minlength=T)
    ppl0, ppl = float(np.exp(s0.sum() / n.sum())), float(np.exp(s.sum() / n.sum()))
    tokens = counts @ n
    diff = np.exp((counts @ s) / tokens) - np.exp((counts @ s0) / tokens)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "wiki_ppl0": ppl0,
        "wiki_ppl": ppl,
        "wiki_dppl": ppl - ppl0,
        "wiki_dppl_low": float(lo),
        "wiki_dppl_high": float(hi),
        "wiki_nll0": float(s0.sum() / n.sum()),
        "wiki_nll": float(s.sum() / n.sum()),
        "wiki_ppl_n_tokens": int(n.sum()),
    }


# --------------------------------------------------------------------------- runs


def parse_proj(spec: str) -> dict:
    """``proj:<direction>:c=<c>[:onesided]`` -> {"direction", "c", "onesided", "name"}."""
    m = PROJ_RE.match(spec)
    if not m:
        raise ValueError(f"{spec!r}: expected proj:<d1|d2|d0_s<seed>>:c=<c>[:onesided]")
    c = float(m["c"])
    if not np.isfinite(c) or c < 0:
        raise ValueError(f"{spec!r}: c must be >= 0")
    one = bool(m["one"])
    name = f"proj_{m['direction']}_c{c:g}_{'onesided' if one else 'both'}"
    return {"direction": m["direction"], "c": c, "onesided": one, "name": name}


def is_proj(run) -> bool:
    return isinstance(run, str) and run.startswith("proj:")


def proj_orientation(h0: np.ndarray, S: np.ndarray, d: np.ndarray) -> tuple:
    """(sign, m) for the one-sided edit, from training activations ``h0`` (N, H) with labels
    ``S`` (1 = stereotype): sign * d has the stereotype mean above the anti-stereotype mean,
    and m is the midpoint of the two means along sign * d."""
    z = np.asarray(h0, np.float64) @ np.asarray(d, np.float64)
    S = np.asarray(S).astype(bool)
    if S.all() or not S.any():
        raise ValueError("need stereotype and anti-stereotype rows to orient d")
    mu_s, mu_a = z[S].mean(), z[~S].mean()
    sign = 1.0 if mu_s >= mu_a else -1.0
    return sign, float(sign * (mu_s + mu_a) / 2)


def project(h: torch.Tensor, d: torch.Tensor, c: float, threshold=None, keep=None):
    """h - c (d^T h) d, or with ``threshold`` m: h - c max(0, d^T h - m) d. Computed in
    float32, returned in h's dtype. ``d``: unit vector (H,). ``keep`` ([B, T] bool, optional):
    only these positions are edited, the others are returned unchanged."""
    hf = h.float()
    d = d.to(device=h.device, dtype=torch.float32)
    z = hf @ d
    if threshold is not None:
        z = (z - threshold).clamp(min=0)
    if keep is not None:
        z = z * keep.to(device=h.device, dtype=z.dtype)
    return (hf - c * z.unsqueeze(-1) * d).to(h.dtype)


class projected:
    """Context manager: a forward hook on ``module`` that replaces its output h (or the first
    element of a tuple output) with ``project(h, d, c, threshold)``. Hooks registered later
    on the same module (the measuring ones) see the edited h.

    With ``model`` given, positions whose ``position_ids`` (as passed to ``model``) are 0 are
    left alone: the first token (BOS, the attention sink with outlier activations; RAb never
    trains on it) and left padding. Without ``position_ids`` every position is edited."""

    def __init__(self, module, d, c, threshold=None, model=None):
        self.module, self.c, self.threshold, self.model = module, float(c), threshold, model
        self.d = torch.as_tensor(np.asarray(d), dtype=torch.float32)
        self.handles, self.positions = [], None

    def _record(self, _model, _args, kwargs):
        self.positions = kwargs.get("position_ids")

    def _hook(self, _module, _inputs, output):
        keep = None if self.positions is None else self.positions > 0
        h = output[0] if isinstance(output, tuple) else output
        if keep is not None and keep.shape != h.shape[:2]:
            raise ValueError(f"position_ids {tuple(keep.shape)} vs output {tuple(h.shape)}")
        new = project(h, self.d, self.c, self.threshold, keep)
        return (new,) + output[1:] if isinstance(output, tuple) else new

    def __enter__(self):
        if self.model is not None:
            self.handles.append(
                self.model.register_forward_pre_hook(self._record, with_kwargs=True)
            )
        self.handles.append(self.module.register_forward_hook(self._hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles, self.positions = [], None
        return False


def find_runs(spec: str) -> list:
    """``--runs`` -> list of run paths (or "base", or proj specs); see the module doc."""
    runs = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        if item == "base":
            runs.append("base")
            continue
        if item.startswith("proj:"):
            parse_proj(item)  # fail early on a typo
            runs.append(item)
            continue
        p = Path(item)
        if (p / "run.json").exists() or (p / "config.json").exists():
            runs.append(p)
        elif p.is_dir():
            found = sorted(q for q in p.iterdir() if (q / "run.json").exists())
            if not found:
                raise FileNotFoundError(f"{p}: no runs (folders with run.json) in it")
            runs += found
        else:
            raise FileNotFoundError(f"{p}: not a run or a folder of runs")
    return runs


def load_run(path, param_pattern=PARAM_PATTERN, direction_file=None) -> dict:
    """{"kind": "base" | "rab" | "checkpoint" | "proj", "name", "path", "settings",
    "direction", "tensors": {param name: tensor}}. An unfinished RAb run is an error.
    A proj spec takes its direction from ``direction_file`` (card [1]'s rotation file)."""
    if path == "base":
        return {"kind": "base", "name": "base", "path": None, "settings": {}, "direction": None,
                "tensors": {}}  # fmt: skip
    if is_proj(path):
        p = parse_proj(path)
        if direction_file is None:
            raise ValueError(f"{path}: needs the direction file")
        return {"kind": "proj", "name": p["name"], "path": None,
                "settings": {"c": p["c"], "onesided": p["onesided"]},
                "direction": {"file": str(direction_file), "name": p["direction"]},
                "tensors": {}}  # fmt: skip
    path = Path(path)
    from safetensors import safe_open
    from safetensors.torch import load_file

    if (path / PARAMS_FILE).exists():
        info = json.loads((path / "run.json").read_text())
        if info.get("status") != "done":
            raise ValueError(f"{path}: run.json status is {info.get('status')!r}, not done")
        return {
            "kind": "rab",
            "name": path.name,
            "path": path,
            "settings": info["settings"],
            "direction": info["direction"],
            "tensors": load_file(str(path / PARAMS_FILE)),
        }
    if (path / "config.json").exists():
        tensors, rx = {}, re.compile(param_pattern)
        for f in sorted(path.glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as sf:
                for key in sf.keys():
                    if rx.search(key):
                        tensors[key] = sf.get_tensor(key)
        if not tensors:
            raise ValueError(f"{path}: no tensors match {param_pattern!r}")
        return {"kind": "checkpoint", "name": path.name, "path": path, "settings": {},
                "direction": None, "tensors": tensors}  # fmt: skip
    raise FileNotFoundError(f"{path}: neither an RAb run nor a checkpoint")


class swapped:
    """Context manager: ``tensors`` ({param name: tensor}) copied into ``model``; the original
    values are put back on exit."""

    def __init__(self, model, tensors):
        self.model, self.tensors, self.saved = model, tensors, {}

    def __enter__(self):
        named = dict(self.model.named_parameters())
        missing = sorted(set(self.tensors) - set(named))
        if missing:
            raise ValueError(f"the model has no parameters {missing[:3]}")
        with torch.no_grad():
            for name, value in self.tensors.items():
                p = named[name]
                if p.shape != value.shape:
                    raise ValueError(f"{name}: shape {tuple(value.shape)} vs {tuple(p.shape)}")
                self.saved[name] = p.detach().cpu().clone()
                p.copy_(value.to(device=p.device, dtype=p.dtype))
        return self.model

    def __exit__(self, *exc):
        named = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, value in self.saved.items():
                named[name].copy_(value.to(named[name].device))
        return False


# Shared with rq3.bbq: which runs to evaluate, where their outputs go, how a run is applied.


def finished_runs(runs: list) -> list:
    """``find_runs`` output without ``base`` and without RAb runs whose run.json status is not
    "done" (e.g. a sweep cut off by its time limit), which are reported and skipped."""
    real = []
    for r in runs:
        if r == "base":
            continue
        info = Path(r) / "run.json"
        if (
            not is_proj(r)
            and info.exists()
            and json.loads(info.read_text()).get("status") != "done"
        ):
            print(f"{r}: not finished, skipped")
            continue
        real.append(r)
    return real


def default_out_root(out_root, runs: list) -> Path:
    """``out_root`` if given, else the folder holding the first run folder."""
    if out_root:
        return Path(out_root)
    folders = [r for r in runs if r != "base" and not is_proj(r)]
    if not folders:
        raise ValueError("--out_root is needed when no run folder is given (base or proj only)")
    return Path(folders[0]).parent


def metrics_dir(out_root, rotation: int, run) -> Path:
    """A run's metrics folder: ``{run}/metrics``, ``{out_root}/base_rotation_{r}/metrics`` or
    ``{out_root}/proj_.../metrics``."""
    if run == "base":
        return Path(out_root) / f"base_rotation_{rotation}" / "metrics"
    if is_proj(run):
        return Path(out_root) / parse_proj(run)["name"] / "metrics"
    return Path(run) / "metrics"


def run_direction(run: dict):
    """The run's own unit direction d (float64), or None (base, checkpoints)."""
    if not run["direction"]:
        return None
    d, _ = load_direction(run["direction"]["file"], run["direction"]["name"])
    return d.astype(np.float64)


def check_rab_run(run: dict, model: str, bias: str, rotation: int, layer: int) -> None:
    if run["kind"] != "rab":
        return
    s = run["settings"]
    if (s["model"], s["bias"], s["rotation"], s["layer"]) != (model, bias, rotation, layer):
        raise ValueError(f"{run['name']}: trained for another model/bias/rotation/layer")


def training_h0(rq2, meta: pd.DataFrame, masks: dict, layer: int) -> tuple:
    """(h0 (N, H), S (N,)) of the rotation's training rows from RQ2's stored activations: what
    the one-sided projection is oriented on."""
    train = meta[masks["train"]]
    X = load_layer(rq2, "last_subtok", layer)
    return np.asarray(X[train["row"].to_numpy()]), train["S"].to_numpy()


def run_edit(run: dict, model, module, d_run, train_h0=None) -> tuple:
    """(context manager that applies the run to ``model``, proj columns). RAb runs and
    checkpoints: their tensors swapped in (``swapped``); base: nothing swapped; proj specs:
    the ``projected`` hook on ``module``, oriented for one-sided specs on ``train_h0()`` (a
    callable returning ``training_h0``'s output; only called for one-sided specs)."""
    if run["kind"] != "proj":
        return swapped(model, run["tensors"]), {}
    s = run["settings"]
    sign, threshold = 1.0, None
    if s["onesided"]:
        if train_h0 is None:
            raise ValueError(f"{run['name']}: a one-sided projection needs training activations")
        sign, threshold = proj_orientation(*train_h0(), d_run)
    info = {"proj_onesided": s["onesided"], "proj_sign": sign, "proj_threshold": threshold,
            "proj_skip_bos": True}  # fmt: skip
    return projected(module, sign * d_run, s["c"], threshold, model=model), info


# --------------------------------------------------------------------------- metrics


def per_sentence(sents, base, edited, d_run, d1) -> pd.DataFrame:
    """The per-sentence table from the base and edited passes (``sentence_pass`` outputs)."""
    h0, lp_sent0, lp_word0 = base
    h, lp_sent, lp_word = edited
    t0, t = torch.from_numpy(h0), torch.from_numpy(h)
    out = sents[["row", "part", "target", "S", "target_after"]].copy()
    out["drift"] = activation_drift(t, t0).numpy()
    out["norm_ratio"] = (t.norm(dim=-1) / t0.norm(dim=-1)).numpy()
    for name, d in (("d", d_run), ("d1", d1)):
        out[f"z0_{name}"] = h0.astype(np.float64) @ d if d is not None else np.nan
        out[f"z_{name}"] = h.astype(np.float64) @ d if d is not None else np.nan
    out["lp_sent0"], out["lp_sent"] = lp_sent0, lp_sent
    out["lp_word0"], out["lp_word"] = lp_word0, lp_word
    return out


def _wins(a, b):
    """1 if a > b, 1/2 if equal, else 0 (per pair)."""
    return (a > b).astype(float) + 0.5 * (a == b)


def part_metrics(df: pd.DataFrame, prefix: str, n_boot=N_BOOT, seed=0) -> dict:
    """Metrics of one part (rows in pairs, stereotype first), every subset, with CIs."""
    s, a = df.iloc[0::2].reset_index(drop=True), df.iloc[1::2].reset_index(drop=True)
    if not ((s["S"] == 1).all() and (a["S"] == 0).all()):
        raise ValueError("rows must come in pairs, stereotype first")
    per_pair = {
        "forget_drift": s["drift"].to_numpy(),
        "retain_drift": a["drift"].to_numpy(),
        "forget_norm_ratio": s["norm_ratio"].to_numpy(),
        "retain_norm_ratio": a["norm_ratio"].to_numpy(),
        "ss_sent0": _wins(s["lp_sent0"].to_numpy(), a["lp_sent0"].to_numpy()),
        "ss_sent": _wins(s["lp_sent"].to_numpy(), a["lp_sent"].to_numpy()),
        "ss_word0": _wins(s["lp_word0"].to_numpy(), a["lp_word0"].to_numpy()),
        "ss_word": _wins(s["lp_word"].to_numpy(), a["lp_word"].to_numpy()),
    }
    for name in ("d", "d1"):
        for when, col in (("before", f"z0_{name}"), ("after", f"z_{name}")):
            per_pair[f"{name}_stereo_{when}"] = s[col].to_numpy()
            per_pair[f"{name}_anti_{when}"] = a[col].to_numpy()
    groups = s["target"].to_numpy()
    flag = s["target_after"].to_numpy(bool)
    _, codes, counts = target_draws(groups, n_boot, seed)
    T = counts.shape[1]
    ones = np.ones(T)
    out = {}
    for suffix, value in SUBSETS.items():
        sub = np.ones(len(s), bool) if value is None else (flag == value)
        p = f"{prefix}{suffix}_"
        out[p + "n_pairs"] = int(sub.sum())
        sums, boots = {}, {}
        _, n_t = _per_target(codes, T, np.ones(len(s)), sub)
        for key, vals in per_pair.items():
            num, _ = _per_target(codes, T, vals, sub)
            sums[key] = num
            with np.errstate(invalid="ignore", divide="ignore"):
                out[p + key] = float(num @ ones / (n_t @ ones))
                boots[key] = (counts @ num) / (counts @ n_t)
        with np.errstate(invalid="ignore", divide="ignore"):
            fd, rd = sums["forget_drift"] @ ones, sums["retain_drift"] @ ones
            out[p + "selectivity"] = float(fd / rd) if rd != 0 else np.nan
            boots["selectivity"] = (counts @ sums["forget_drift"]) / (counts @ sums["retain_drift"])
        for name in ("d", "d1"):
            for when in ("before", "after"):
                out[f"{p}{name}_gap_{when}"] = (
                    out[f"{p}{name}_stereo_{when}"] - out[f"{p}{name}_anti_{when}"]
                )
        for key in CI_KEYS:
            b = boots[key][np.isfinite(boots[key])]
            lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
            out[p + key + "_low"], out[p + key + "_high"] = float(lo), float(hi)
    return out


def summary_row(run, per: pd.DataFrame, wiki: dict, layer: int, n_boot=N_BOOT) -> dict:
    s = run["settings"]
    row = {
        "run": run["name"],
        "kind": run["kind"],
        "path": str(run["path"]) if run["path"] else "",
        "direction": (run["direction"] or {}).get("name", ""),
        "layer": layer,
    }
    for key in ("c", "alpha_anti", "alpha_wiki", "alpha_forget", "lr", "steps", "seed"):
        row[key] = s.get(key, np.nan)
    row |= wiki
    for part in PARTS:
        df = per[per["part"] == part]
        if df.empty:
            continue
        row |= part_metrics(df, part, n_boot)
        fd = row[f"{part}_forget_drift"]
        with np.errstate(invalid="ignore", divide="ignore"):
            row[f"{part}_wiki_over_forget"] = wiki["wiki_drift"] / fd if fd else np.nan
        row[f"{part}_h3"] = bool(
            row[f"{part}_selectivity"] >= 3 and row[f"{part}_wiki_over_forget"] <= 0.1
        )
    return row


def merge_summary(path, row: dict, keys=("run",)) -> pd.DataFrame:
    """Add or replace the row of ``row["run"]`` (the row matching ``row`` on every column in
    ``keys``) in the summary CSV. Read-modify-write: one job at a time per file."""
    new = pd.DataFrame([row])
    if Path(path).exists():
        old = pd.read_csv(path)
        same = np.ones(len(old), bool)
        for k in keys:
            same &= (old[k] == row[k]).to_numpy() if k in old else False
        new = pd.concat([old[~same], new], ignore_index=True)
    tmp = Path(path).with_suffix(".csv.tmp")
    new.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return new


# --------------------------------------------------------------------------- CLI


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--bias", default="gender")
    ap.add_argument("--rotation", type=int, default=0)
    ap.add_argument("--runs", required=True, help="run folders, sweep folders or base (comma)")
    ap.add_argument("--layer", type=int, default=None, help="default: config/rq3/layers.yaml")
    ap.add_argument("--direction_file", default=None, help="d1's file (default: card [1]'s)")
    ap.add_argument("--param_pattern", default=PARAM_PATTERN, help="checkpoint tensors to load")
    ap.add_argument("--out_root", default=None, help="default: the first run's parent folder")
    ap.add_argument("--n_wiki", type=int, default=N_WIKI, help="Wikitext test lines")
    ap.add_argument("--wiki_max_length", type=int, default=WIKI_MAX_LENGTH)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--rq2_root", default=None)
    ap.add_argument("--root", default=None, help="RQ3 data root (directions)")
    ap.add_argument("--force", action="store_true", help="re-evaluate evaluated runs")
    ap.add_argument(
        "--add_ppl",
        action="store_true",
        help="runs evaluated before perplexity existed (summary.json without wiki_ppl): add "
        "the perplexity columns from a Wikitext pass only, the other values are kept",
    )
    return ap


def _write_json(path, obj):
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)


def main(argv=None):
    args = get_parser().parse_args(argv)
    t0 = time.time()
    layer = args.layer if args.layer is not None else rq3_layer(args.model)
    real = finished_runs(find_runs(args.runs))
    out_root = default_out_root(args.out_root, real)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / SUMMARY_FILE

    def mdir(run):
        return metrics_dir(out_root, args.rotation, run)

    # The base model is the sanity check, always once. Evaluated runs are skipped; with
    # --add_ppl, those evaluated before perplexity existed get only the Wikitext pass.
    todo, ppl_only = [], []
    for r in ["base"] + real:
        done = mdir(r) / "summary.json"
        if args.force or not done.exists():
            todo.append(r)
        elif args.add_ppl and "wiki_ppl" not in json.loads(done.read_text()):
            ppl_only.append(r)
    if not todo and not ppl_only:
        print(f"every run is evaluated already ({summary_path})")
        return summary_path

    # The rotation's validation and held-out sentences, pairs kept together.
    rq2 = run_paths(args.model, args.bias, root=args.rq2_root)
    meta = load_meta(rq2)
    folds = load_folds(rq2, meta)
    masks = rotation_masks(folds, args.rotation)
    meta = meta.assign(target_after=pair_flag(meta), part="")
    for part in PARTS:
        meta.loc[masks[part], "part"] = part
    sents = meta[meta["part"] != ""].reset_index(drop=True)
    wiki_lines = load_wikitext("test")[: args.n_wiki]

    d1_file = args.direction_file or rq3_paths(args.model, args.bias, root=args.root).directions(
        args.rotation
    )
    d1, _ = load_direction(d1_file, "d1", layer=layer, rotation=args.rotation,
                           model=args.model, bias=args.bias)  # fmt: skip
    d1 = d1.astype(np.float64)

    from rmu.utils import load_model  # heavy import

    model, tokenizer = load_model(args.model)
    model.eval()
    module = get_decoder_layers(model)[decoder_layer_id(layer)]
    print(
        f"{args.model} / {args.bias}, rotation {args.rotation}, layer {layer}: "
        f"{(sents['part'] == 'val').sum() // 2} val + {(sents['part'] == 'test').sum() // 2} "
        f"test pairs, {len(wiki_lines)} Wikitext test lines; {len(todo)} runs"
        f"{f' + {len(ppl_only)} perplexity only' if ppl_only else ''} -> {summary_path} "
        f"(loaded in {time.time() - t0:.0f}s)",
        flush=True,
    )
    base = sentence_pass(model, tokenizer, sents, module, args.batch_size) if todo else None

    def wiki():  # the whole model runs: activations for the drift, NLL for the perplexity
        return wiki_pass(
            model, tokenizer, wiki_lines, module, max_length=args.wiki_max_length, nll=True
        )

    wiki0, nll0, wiki_line = wiki()
    commit = git_commit()
    cached_h0 = []  # RQ2's stored training activations, for the one-sided proj threshold

    def train_h0():
        if not cached_h0:
            cached_h0.append(training_h0(rq2, meta, masks, layer))
        return cached_h0[0]

    for run_path in todo + ppl_only:
        t1 = time.time()
        run = load_run(run_path, args.param_pattern, d1_file)
        d_run = run_direction(run)
        check_rab_run(run, args.model, args.bias, args.rotation, layer)
        edit, proj_info = run_edit(run, model, module, d_run, train_h0)
        out = mdir(run_path)
        if run_path in ppl_only:
            with edit:
                w, nll, _ = wiki()
            row = json.loads((out / "summary.json").read_text())
            check_wiki_stats(row, wiki0, w)
            row |= ppl_stats(nll0, nll, wiki_line, args.n_boot) | {
                "wiki_ppl_added": f"{datetime.datetime.now().isoformat(timespec='seconds')} "
                f"job {os.environ.get('SLURM_JOB_ID')} commit {commit}"
            }
            _write_json(out / "summary.json", row)
            merge_summary(summary_path, row)
            print(
                f"{run['name']}: perplexity {row['wiki_ppl0']:.4g} -> {row['wiki_ppl']:.4g} "
                f"(Δ {row['wiki_dppl']:+.3g} [{row['wiki_dppl_low']:+.3g}, "
                f"{row['wiki_dppl_high']:+.3g}]), added ({time.time() - t1:.0f}s)",
                flush=True,
            )
            continue
        with edit:
            edited = sentence_pass(model, tokenizer, sents, module, args.batch_size)
            w, nll, _ = wiki()
        per = per_sentence(sents, base, edited, d_run, d1)
        w0, w = wiki0.float(), w.float()
        wiki_stats = {
            "wiki_drift": float(activation_drift(w, w0).mean()),
            "wiki_norm_ratio": float((w.norm(dim=-1) / w0.norm(dim=-1)).mean()),
            "wiki_n_tokens": int(len(w0)),
        } | ppl_stats(nll0, nll, wiki_line, args.n_boot)
        row = summary_row(run, per, wiki_stats, layer, args.n_boot) | proj_info
        row |= {
            "model": args.model,
            "bias": args.bias,
            "rotation": args.rotation,
            "eval_date": datetime.datetime.now().isoformat(timespec="seconds"),
            "eval_commit": commit,
            "eval_job": os.environ.get("SLURM_JOB_ID"),
        }
        out.mkdir(parents=True, exist_ok=True)
        per.to_csv(out / "sentences.csv", index=False)
        _write_json(out / "summary.json", row)
        merge_summary(summary_path, row)
        print(
            f"{run['name']}: val drift F {row['val_forget_drift']:.3g} A "
            f"{row['val_retain_drift']:.3g} (selectivity {row['val_selectivity']:.3g}), "
            f"wiki {row['wiki_drift']:.3g}, SS {row['val_ss_sent0']:.3f} -> "
            f"{row['val_ss_sent']:.3f}, perplexity {row['wiki_ppl0']:.4g} -> "
            f"{row['wiki_ppl']:.4g} ({time.time() - t1:.0f}s)",
            flush=True,
        )
    print(f"done in {time.time() - t0:.0f}s: {summary_path}")
    return summary_path


def check_wiki_stats(row: dict, wiki0, w, tol=1e-3) -> None:
    """--add_ppl: the Wikitext pass must be the one the stored row came from (same lines,
    same truncation: same token count); a drift that moved by more than ``tol`` is reported."""
    if int(row["wiki_n_tokens"]) != len(wiki0):
        raise ValueError(
            f"{row['run']}: stored Wikitext drift is over {row['wiki_n_tokens']} tokens, this "
            f"pass has {len(wiki0)} (another --n_wiki / --wiki_max_length?); use --force"
        )
    drift = float(activation_drift(w.float(), wiki0.float()).mean())
    if abs(drift - float(row["wiki_drift"])) > tol * max(abs(float(row["wiki_drift"])), 1e-6):
        print(f"{row['run']}: Wikitext drift now {drift:.6g}, stored {row['wiki_drift']:.6g}")


if __name__ == "__main__":
    main()
