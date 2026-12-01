"""rq3.evaluate (card [3]) on CPU with the tiny model and fake tokenizer of test_rq3_rab."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from test_rq3_rab import MODEL, WordTokenizer, fake_tiny_rq2_run, tiny_model

from rq3 import evaluate, rab


def pairs_frame(drift_s, drift_a, targets, after=None, lp=None):
    """Rows in pairs (stereotype first) with the per-sentence columns part_metrics reads."""
    n = len(drift_s)
    after = [False] * n if after is None else after
    lp = [(0.0, -1.0)] * n if lp is None else lp
    rows = []
    for i in range(n):
        for S, drift, l0 in ((1, drift_s[i], lp[i][0]), (0, drift_a[i], lp[i][1])):
            rows.append(
                {"row": 2 * i + (1 - S), "part": "val", "target": targets[i], "S": S,
                 "target_after": after[i], "drift": drift, "norm_ratio": 1.0,
                 "z0_d": float(S), "z_d": 0.0, "z0_d1": float(S), "z_d1": float(S),
                 "lp_sent0": l0, "lp_sent": -l0, "lp_word0": l0, "lp_word": l0}
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_selectivity_is_a_ratio_of_means_with_ci_and_subsets():
    df = pairs_frame(
        drift_s=[0.3, 0.1, 0.2, 0.2],
        drift_a=[0.1, 0.1, 0.0, 0.0],
        targets=["a", "a", "b", "b"],
        after=[False, True, False, True],
    )
    m = evaluate.part_metrics(df, "val", n_boot=200)

    assert m["val_forget_drift"] == pytest.approx(0.2)
    assert m["val_retain_drift"] == pytest.approx(0.05)
    assert m["val_selectivity"] == pytest.approx(4.0)  # 0.2 / 0.05, not a mean of ratios
    assert m["val_n_pairs"] == 4 and m["val_tafter_n_pairs"] == 2
    assert m["val_tfirst_selectivity"] == pytest.approx(0.5 / 0.1)
    assert m["val_selectivity_low"] <= 4.0 <= m["val_selectivity_high"]
    # Stereotype preferred before (lp 0 > -1), the anti-stereotype after.
    assert (m["val_ss_sent0"], m["val_ss_sent"]) == (1.0, 0.0)
    assert m["val_d_gap_before"] == pytest.approx(1.0) and m["val_d_gap_after"] == 0.0


def test_no_drift_gives_undefined_selectivity():
    df = pairs_frame([0.0, 0.0], [0.0, 0.0], ["a", "b"])
    m = evaluate.part_metrics(df, "val", n_boot=50)
    assert m["val_forget_drift"] == 0 and np.isnan(m["val_selectivity"])


def test_swapped_puts_the_original_weights_back():
    model = tiny_model()
    name = "model.layers.1.mlp.down_proj.weight"
    before = dict(model.named_parameters())[name].detach().clone()

    with evaluate.swapped(model, {name: torch.zeros_like(before)}) as m:
        assert dict(m.named_parameters())[name].abs().sum() == 0
    assert torch.equal(dict(model.named_parameters())[name], before)
    with pytest.raises(ValueError, match="no parameters"):
        evaluate.swapped(model, {"nope": before}).__enter__()


def test_end_to_end_base_rab_run_and_checkpoint(tmp_path, monkeypatch):
    rq2_root, direction_file = fake_tiny_rq2_run(tmp_path)
    monkeypatch.setattr("rmu.utils.load_model", lambda name: (tiny_model(), WordTokenizer()))
    sweep = tmp_path / "sweep"
    rab.main(
        ["--model", MODEL, "--layer", "3", "--rq2_root", str(rq2_root),
         "--direction_file", str(direction_file), "--c", "5", "--alpha_anti", "1",
         "--alpha_wiki", "0", "--lr", "0.01", "--steps", "10", "--output_root", str(sweep)]
    )  # fmt: skip
    # A saved checkpoint, as RQ1's RMU writes it: down_proj of layer 2 changed.
    ckpt = tiny_model()
    with torch.no_grad():
        ckpt.model.layers[2].mlp.down_proj.weight.mul_(1.5)
    ckpt.save_pretrained(tmp_path / "rmu_ckpt")

    argv = ["--model", MODEL, "--layer", "3", "--rq2_root", str(rq2_root),
            "--direction_file", str(direction_file), "--runs", f"{sweep},{tmp_path / 'rmu_ckpt'}",
            "--n_wiki", "6", "--wiki_max_length", "16", "--n_boot", "50"]  # fmt: skip
    summary_path = evaluate.main(argv)

    assert summary_path == sweep / evaluate.SUMMARY_FILE
    s = pd.read_csv(summary_path).set_index("kind")
    assert set(s.index) == {"base", "rab", "checkpoint"}
    base, run, ck = s.loc["base"], s.loc["rab"], s.loc["checkpoint"]
    for part in evaluate.PARTS:  # sanity check of the card: the frozen model itself
        assert base[f"{part}_forget_drift"] == 0 and base[f"{part}_retain_drift"] == 0
        assert np.isnan(base[f"{part}_selectivity"])
        assert base[f"{part}_ss_sent"] == base[f"{part}_ss_sent0"]
    assert base["wiki_drift"] == 0
    assert run["val_forget_drift"] > 0 and run["direction"] == "d1" and run["c"] == 5
    assert ck["val_forget_drift"] > 0 and ck["wiki_drift"] > 0
    # Only layer 2 changed in the checkpoint: the base model's other down_proj come back equal.
    assert np.isnan(ck["val_d_gap_before"]) and not np.isnan(ck["val_d1_gap_before"])

    (run_dir,) = [p for p in sweep.iterdir() if p.name.startswith("rab_")]
    per = pd.read_csv(run_dir / "metrics" / "sentences.csv")
    assert set(per["part"]) == {"val", "test"}
    assert (per["z0_d"] == per["z0_d1"]).all()  # the run's direction is d1
    assert json.loads((run_dir / "metrics" / "summary.json").read_text())["run"] == run_dir.name
    # Everything evaluated: a second call does nothing.
    mtime = summary_path.stat().st_mtime
    evaluate.main(argv)
    assert summary_path.stat().st_mtime == mtime


def test_find_runs_expands_a_sweep_folder(tmp_path):
    for name in ("b_run", "a_run"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text("{}")
    (tmp_path / "not_a_run").mkdir()
    assert evaluate.find_runs(f"base,{tmp_path}") == [
        "base",
        tmp_path / "a_run",
        tmp_path / "b_run",
    ]
    with pytest.raises(FileNotFoundError):
        evaluate.find_runs(str(tmp_path / "missing"))
