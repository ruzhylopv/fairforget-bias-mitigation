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


def test_parse_proj_names_and_rejects_typos():
    p = evaluate.parse_proj("proj:d1:c=20:onesided")
    assert p == {"direction": "d1", "c": 20.0, "onesided": True, "name": "proj_d1_c20_onesided"}
    assert evaluate.parse_proj("proj:d0_s3:c=1")["name"] == "proj_d0_s3_c1_both"
    for bad in ("proj:d3:c=1", "proj:d1", "proj:d1:c=1:twosided", "proj:d1:c=-1"):
        with pytest.raises(ValueError):
            evaluate.parse_proj(bad)


def test_project_removes_flips_or_thresholds_the_d_coordinate():
    torch.manual_seed(0)
    d = torch.nn.functional.normalize(torch.randn(8), dim=0)
    h = torch.randn(3, 5, 8)
    assert torch.equal(evaluate.project(h, d, 0.0), h)  # c = 0: untouched
    assert torch.allclose(evaluate.project(h, d, 1.0) @ d, torch.zeros(3, 5), atol=1e-5)
    assert torch.allclose(evaluate.project(h, d, 20.0) @ d, -19 * (h @ d), atol=1e-4)
    # The part orthogonal to d is never touched.
    out = evaluate.project(h, d, 20.0)
    assert torch.allclose(out - (out @ d)[..., None] * d, h - (h @ d)[..., None] * d, atol=1e-5)
    # One-sided: tokens at or below m are untouched, those above are moved to m (c = 1).
    m = 0.1
    one = evaluate.project(h, d, 1.0, threshold=m)
    below = (h @ d) <= m
    assert torch.equal(one[below], h[below])
    assert torch.allclose((one @ d)[~below], torch.full_like((one @ d)[~below], m), atol=1e-5)
    assert evaluate.project(h.bfloat16(), d, 1.0).dtype == torch.bfloat16


def test_proj_orientation_from_training_means():
    d = np.array([1.0, 0.0])
    h0 = np.array([[3.0, 9], [5.0, 1], [-1.0, 2], [1.0, 0]])  # stereo 4, anti 0 along d
    assert evaluate.proj_orientation(h0, np.array([1, 1, 0, 0]), d) == (1.0, 2.0)
    # Labels swapped: d is flipped, and m is the midpoint along -d.
    assert evaluate.proj_orientation(h0, np.array([0, 0, 1, 1]), d) == (-1.0, -2.0)
    with pytest.raises(ValueError):
        evaluate.proj_orientation(h0, np.ones(4), d)


def test_projected_hook_edits_the_layer_output_and_is_removed():
    model = tiny_model()
    module = model.model.layers[2]
    d = np.zeros(module.mlp.down_proj.weight.shape[0], np.float32)
    d[0] = 1.0
    ids = torch.tensor([[1, 2, 3, 4]])
    h0 = rab.layer_output(model, {"input_ids": ids}, module, grad=False)
    with evaluate.projected(module, d, 1.0):
        h = rab.layer_output(model, {"input_ids": ids}, module, grad=False)
    assert torch.allclose(h[..., 0], torch.zeros_like(h[..., 0]))
    assert torch.equal(h[..., 1:], h0[..., 1:])
    assert torch.equal(rab.layer_output(model, {"input_ids": ids}, module, grad=False), h0)


def test_projected_skips_bos_and_padding_when_given_the_model():
    model = tiny_model()
    module = model.model.layers[2]
    d = np.zeros(module.mlp.down_proj.weight.shape[0], np.float32)
    d[0] = 1.0
    # Row 0 left-padded by one: positions [pad, BOS, w, w]; row 1: [BOS, w, w, w].
    inputs = {
        "input_ids": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
        "position_ids": torch.tensor([[0, 0, 1, 2], [0, 1, 2, 3]]),
    }
    h0 = rab.layer_output(model, inputs, module, grad=False)
    with evaluate.projected(module, d, 1.0, model=model):
        h = rab.layer_output(model, inputs, module, grad=False)
    edited = inputs["position_ids"] > 0
    assert torch.allclose(h[..., 0][edited], torch.zeros(int(edited.sum())))
    assert torch.equal(h[~edited], h0[~edited])  # BOS and padding untouched


def test_end_to_end_proj_runs(tmp_path, monkeypatch):
    rq2_root, direction_file = fake_tiny_rq2_run(tmp_path)
    monkeypatch.setattr("rmu.utils.load_model", lambda name: (tiny_model(), WordTokenizer()))
    out_root = tmp_path / "proj"
    specs = "proj:d1:c=0,proj:d1:c=1,proj:d1:c=1:onesided,proj:d0_s2:c=20"
    argv = ["--model", MODEL, "--layer", "3", "--rq2_root", str(rq2_root),
            "--direction_file", str(direction_file), "--runs", specs, "--out_root", str(out_root),
            "--n_wiki", "6", "--wiki_max_length", "16", "--n_boot", "50"]  # fmt: skip

    summary_path = evaluate.main(argv)

    s = pd.read_csv(summary_path).set_index("run")
    assert set(s.index) == {"base", "proj_d1_c0_both", "proj_d1_c1_both", "proj_d1_c1_onesided",
                            "proj_d0_s2_c20_both"}  # fmt: skip
    c0, c1, one = s.loc["proj_d1_c0_both"], s.loc["proj_d1_c1_both"], s.loc["proj_d1_c1_onesided"]
    assert c0["kind"] == "proj" and c0["val_forget_drift"] == 0 and c0["wiki_drift"] == 0
    for part in evaluate.PARTS:  # c = 1 removes d1: both sides end at 0 along d1
        assert abs(c1[f"{part}_d1_stereo_after"]) < 1e-3 and abs(c1[f"{part}_d1_anti_after"]) < 1e-3
        assert c1[f"{part}_forget_drift"] > 0
    assert one["proj_onesided"] and np.isfinite(one["proj_threshold"])
    assert c1["c"] == 1 and s.loc["proj_d0_s2_c20_both", "direction"] == "d0_s2"
    per = pd.read_csv(out_root / "proj_d1_c1_onesided" / "metrics" / "sentences.csv")
    z0 = one["proj_sign"] * per["z0_d1"]
    assert (per.loc[z0 <= one["proj_threshold"], "drift"].abs() < 1e-6).all()
    # The hook is gone: a base row computed afterwards is still exact (re-run with --force).
    evaluate.main(argv[:9] + ["base", "--out_root", str(out_root), "--n_wiki", "6",
                              "--wiki_max_length", "16", "--n_boot", "50", "--force"])  # fmt: skip
    b = pd.read_csv(summary_path).set_index("run").loc["base"]
    assert b["val_forget_drift"] == 0 and b["wiki_drift"] == 0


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


# --------------------------------------------------------------------------- perplexity


def test_wiki_pass_nll_is_the_models_own_loss_and_ignores_padding():
    model, tok = tiny_model(), WordTokenizer()
    module = model.model.layers[2]
    lines = ["a b c d e f", "x y", "p q r s"]
    h, nll, line = evaluate.wiki_pass(model, tok, lines, module, batch_size=3, nll=True)
    # The activations are those of the pass that stops at the hooked layer.
    assert torch.equal(h, evaluate.wiki_pass(model, tok, lines, module, batch_size=3))
    # Every word token is scored once (BOS and padding never), each line's own tokens.
    assert line.tolist() == [0] * 6 + [1] * 2 + [2] * 4
    for i, text in enumerate(lines):  # alone (no padding): Hugging Face's own loss
        ids = torch.tensor([tok.ids(text)])
        loss = model(input_ids=ids, labels=ids).loss.item()
        assert nll[line == i].mean() == pytest.approx(loss, rel=1e-5)
    ppl = evaluate.ppl_stats(nll, nll, line, n_boot=50)
    assert ppl["wiki_ppl"] == pytest.approx(np.exp(nll.mean()))
    assert ppl["wiki_ppl_n_tokens"] == 12


def test_predicted_mask_skips_padding_bos_and_a_first_token_without_context():
    enc = {
        "words": torch.tensor([[False, False, True, True], [True, True, True, True]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
    }
    # Row 0: [pad, BOS, w, w]; row 1 has no BOS (Qwen3): its first token is not predicted.
    assert evaluate.predicted_mask(enc).tolist() == [[False, True, True], [True, True, True]]


def test_ppl_stats_paired_difference_and_ci():
    rng = np.random.default_rng(0)
    line = np.repeat(np.arange(10), 5)
    nll0 = rng.uniform(1, 3, 50)
    same = evaluate.ppl_stats(nll0, nll0.copy(), line, n_boot=200)
    assert same["wiki_dppl"] == 0 and same["wiki_dppl_low"] == same["wiki_dppl_high"] == 0
    worse = evaluate.ppl_stats(nll0, nll0 + 0.1, line, n_boot=200)
    assert worse["wiki_ppl"] == pytest.approx(worse["wiki_ppl0"] * np.exp(0.1))
    assert 0 < worse["wiki_dppl_low"] <= worse["wiki_dppl"] <= worse["wiki_dppl_high"]
    with pytest.raises(ValueError, match="different tokens"):
        evaluate.ppl_stats(nll0, nll0[:-1], line, n_boot=10)


def test_end_to_end_perplexity_unchanged_by_zero_edits_and_add_ppl(tmp_path, monkeypatch):
    rq2_root, direction_file = fake_tiny_rq2_run(tmp_path)
    monkeypatch.setattr("rmu.utils.load_model", lambda name: (tiny_model(), WordTokenizer()))
    sweep = tmp_path / "sweep"
    common = ["--model", MODEL, "--layer", "3", "--rq2_root", str(rq2_root),
              "--direction_file", str(direction_file)]  # fmt: skip
    # lr 0: the trained matrices are written back unchanged, a run with zero edits.
    rab.main(common + ["--c", "5", "--alpha_anti", "1", "--alpha_wiki", "0", "--lr", "0",
                       "--steps", "2", "--output_root", str(sweep)])  # fmt: skip
    argv = common + ["--runs", f"{sweep},proj:d1:c=0,proj:d1:c=20", "--n_wiki", "6",
                     "--wiki_max_length", "16", "--n_boot", "50"]  # fmt: skip

    summary_path = evaluate.main(argv)

    s = pd.read_csv(summary_path).set_index("run")
    assert len(s) == 4
    for run in s.index:
        assert s.loc[run, "wiki_ppl0"] == s.loc["base", "wiki_ppl0"] > 1
        assert s.loc[run, "wiki_ppl_n_tokens"] == s.loc["base", "wiki_ppl_n_tokens"] > 0
    for run in ("base", "rab", "proj_d1_c0_both"):
        row = s.loc[run] if run != "rab" else s[s["kind"] == "rab"].iloc[0]
        assert row["wiki_ppl"] == row["wiki_ppl0"] and row["wiki_dppl"] == 0
        assert row["wiki_dppl_low"] == row["wiki_dppl_high"] == 0
    flip = s.loc["proj_d1_c20_both"]
    assert flip["wiki_dppl"] != 0 and flip["wiki_dppl_low"] <= flip["wiki_dppl_high"]

    # Runs evaluated before perplexity existed: drop the columns, as an old summary.json has.
    ppl_cols = [c for c in s.columns if c.startswith("wiki_ppl") or c.startswith("wiki_dppl")
                or c.startswith("wiki_nll")]  # fmt: skip
    old = {}
    for summary in sweep.rglob("summary.json"):
        row = json.loads(summary.read_text())
        old[row["run"]] = row
        summary.write_text(json.dumps({k: v for k, v in row.items() if k not in ppl_cols}))
    pd.read_csv(summary_path).drop(columns=ppl_cols).to_csv(summary_path, index=False)
    mtime = summary_path.stat().st_mtime
    evaluate.main(argv)  # without --add_ppl: everything counts as evaluated
    assert summary_path.stat().st_mtime == mtime

    evaluate.main(argv + ["--add_ppl"])

    again = pd.read_csv(summary_path).set_index("run")
    for run, row in old.items():
        new = json.loads((metrics_dir_of(sweep, run) / "summary.json").read_text())
        assert {k: new[k] for k in ppl_cols} == pytest.approx({k: row[k] for k in ppl_cols})
        assert new["val_forget_drift"] == row["val_forget_drift"] and "wiki_ppl_added" in new
        assert again.loc[run, "wiki_ppl"] == pytest.approx(row["wiki_ppl"])


def metrics_dir_of(sweep, run):
    if run == "base":
        return sweep / "base_rotation_0" / "metrics"
    return sweep / run / "metrics"
