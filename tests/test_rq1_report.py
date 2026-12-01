"""scripts/rq1_report.py and scripts/rq1_compare_logs.py on small synthetic run folders."""

import importlib.util
import json

import pandas as pd
import pytest

from rmu.config import PROJECT_ROOT


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rq1_report = load_script("rq1_report")
rq1_compare_logs = load_script("rq1_compare_logs")


def losses(steps=40, k=0.8, cos_u=0.1, retain_k=0.8, retain_cos_u=0.1):
    """A losses.csv whose last steps have the given k and cos(a, u)."""
    rows = []
    for step in range(steps):
        rows.append(
            {
                "step": step,
                "unlearn_loss": 0.75,
                "unlearn_loss_frozen": 1.0,
                "forget_norm_ratio": k,
                "forget_cos_u": cos_u + 0.001 * step,
                "retain_norm_ratio": retain_k,
                "retain_cos_u": retain_cos_u + 0.001 * step,
                "unlearn_cosine_sim": 0.98,
                "retain_cosine_sim": 0.98,
                "frozen_word_norm": 100.0,
                "frozen_special_norm": 2700.0,
                "forget_ids": f"s{step}",
            }
        )
    return pd.DataFrame(rows)


def sweep():
    return pd.DataFrame(
        {
            "layer": [0, 4, 8],
            "steps": [30, 30, 30],
            "forget_k": [0.8, 0.85, 0.9],
            "forget_cos_u": [0.05, 0.2, 0.1],
            "forget_drop": [0.2, 0.3, 0.35],
            "forget_shrinkage": [0.18, 0.14, 0.2],
            "forget_rotation": [0.04, 0.17, 0.09],
            "retain_k": [0.8, 0.85, 0.9],
            "retain_cos_u": [0.05, 0.2, 0.1],
            "retain_shrinkage": [0.18, 0.14, 0.2],
            "retain_rotation": [0.04, 0.17, 0.09],
        }
    )


def test_run_summary_has_the_predicted_optimum_and_the_decomposition():
    out = rq1_report.summarize_run(losses(k=0.8, cos_u=0.1), alpha=5.0, last=10)

    assert out["predicted_k"] == pytest.approx(5 / 6)
    assert out["forget_k"] == pytest.approx(0.8)
    assert out["forget_k_minus_predicted"] == pytest.approx(0.8 - 5 / 6)
    assert out["forget_shrinkage"] == pytest.approx((1 - 0.8**2) / 2)
    mean_cos = 0.1 + 0.001 * sum(range(30, 40)) / 10  # the last 10 steps only
    assert out["forget_cos_u"] == pytest.approx(mean_cos)
    assert out["forget_rotation"] == pytest.approx(0.8 * mean_cos)
    assert out["forget_drop"] == pytest.approx(0.25)
    assert out["corr_cos_u"] == pytest.approx(1.0)
    assert out["special_to_word"] == pytest.approx(27.0)


def test_best_layers_matches_the_old_script():
    best = rq1_report.best_layers(sweep()).set_index("criterion")

    assert best.loc["largest rotation term", "layer"] == 4
    assert best.loc["largest forget drop", "layer"] == 8
    shares = {0: 0.04 / 0.22, 4: 0.17 / 0.31, 8: 0.09 / 0.29}
    assert best.loc["largest rotation share", "layer"] == max(shares, key=shares.get)


def test_report_over_a_run_folder(tmp_path):
    for bias in ["race", "gender"]:
        folder = tmp_path / "lapa-12b-instruct" / bias
        for run, extra in [("l7-paired", {}), ("l32-split", {"split": True})]:
            (folder / run).mkdir(parents=True)
            losses().to_csv(folder / run / "losses.csv", index=False)
            config = {"alpha": [10.0], "layer_id": int(run[1:].split("-")[0]), **extra}
            (folder / run / "rmu_config.json").write_text(json.dumps(config))
        (folder / "sweep").mkdir()
        sweep().to_csv(folder / "sweep" / "sweep.csv", index=False)
        (folder / "activation").mkdir()
        pd.DataFrame(
            {
                "layer": [7, 32],
                "word_norm_mean": [100.0, 2000.0],
                "special_norm_mean": [2700.0, 9000.0],
                "special_to_word": [27.0, 4.5],
            }
        ).to_csv(folder / "activation" / "activation_norms.csv", index=False)

    rq1_report.main(["--root", str(tmp_path), "--last", "10"])

    runs = pd.read_csv(tmp_path / "rq1_runs.csv")
    assert list(runs["bias"]) == ["gender", "gender", "race", "race"]  # gender first
    assert set(runs["alpha"]) == {10.0}  # from rmu_config.json, not the --alpha default
    assert runs["predicted_k"].iloc[0] == pytest.approx(10 / 11)
    assert set(zip(runs["run"], runs["layer"], runs["data"])) == {
        ("l7-paired", 7, "paired"),
        ("l32-split", 32, "split"),
    }
    assert len(pd.read_csv(tmp_path / "rq1_sweep.csv")) == 6
    assert len(pd.read_csv(tmp_path / "rq1_best_layers.csv")) == 6
    assert len(pd.read_csv(tmp_path / "rq1_activation.csv")) == 4
    summary = (tmp_path / "rq1_summary.md").read_text()
    assert "## Layer sweep" in summary and "| race |" not in summary.split("##")[0]
    assert (tmp_path / "fig_selectivity.png").exists()
    assert (tmp_path / "lapa-12b-instruct" / "race" / "sweep" / "sweep.png").exists()


def test_run_folder_without_config_uses_its_name_and_the_default_alpha(tmp_path):
    (tmp_path / "l7-split").mkdir()

    assert rq1_report.run_info(tmp_path / "l7-split") == {"layer": 7, "data": "split", "alpha": 5.0}


# --------------------------------------------------------------------------- compare


def test_identical_logs_pass_and_new_columns_are_ignored():
    old = losses().drop(columns=["frozen_word_norm", "frozen_special_norm"])
    ok, rows, notes = rq1_compare_logs.compare(old, losses())

    assert ok
    assert all(row["identical"] for row in rows)
    assert any("only in NEW" in note and "frozen_word_norm" in note for note in notes)


def test_a_changed_value_or_batch_fails():
    new = losses()
    new.loc[5, "unlearn_loss"] = 0.76
    ok, rows, _ = rq1_compare_logs.compare(losses(), new)
    assert not ok
    assert {r["column"]: r["result"] for r in rows}["unlearn_loss"] == "FAIL"

    new = losses()
    new.loc[3, "forget_ids"] = "other"
    ok, _, notes = rq1_compare_logs.compare(losses(), new)
    assert not ok and any("forget_ids differ" in note for note in notes)


def test_tiny_noise_passes_within_rtol_and_rows_are_matched_by_layer():
    new = sweep().iloc[::-1].copy()  # row order does not matter
    new["forget_drop"] *= 1 + 1e-9
    ok, _, _ = rq1_compare_logs.compare(sweep(), new, rtol=1e-6)
    assert ok
    ok, _, _ = rq1_compare_logs.compare(sweep(), new, rtol=0)
    assert not ok


def test_cli_exit_code(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    losses().to_csv(a, index=False)
    losses(k=0.7).to_csv(b, index=False)

    assert rq1_compare_logs.main([str(a), str(a)]) == 0
    assert rq1_compare_logs.main([str(a), str(b)]) == 1


def test_a_sweep_with_more_layers_is_compared_on_the_old_layers():
    old = sweep()
    more = pd.concat([sweep(), sweep().assign(layer=[1, 2, 3])], ignore_index=True)
    ok, _, notes = rq1_compare_logs.compare(old, more)
    assert ok and any("only in NEW" in note for note in notes)

    ok, _, notes = rq1_compare_logs.compare(old, sweep().iloc[:2])
    assert not ok and any("missing" in note for note in notes)


def test_report_reads_rotation_folders_and_held_out_drift(tmp_path):
    bias_dir = tmp_path / "lapa-12b-instruct" / "race"
    old = bias_dir / "l7-paired"  # --data stereoset: no rotation
    new = bias_dir / "rotation_0" / "l7-paired"
    for run in (old, new):
        run.mkdir(parents=True)
        losses().to_csv(run / "losses.csv", index=False)
    drift = []
    for step, value in ((0, 0.0), (40, 0.25)):
        for name in ("val_forget", "val_retain", "test_forget", "test_retain", "wikitext"):
            positions = ["words"] if name == "wikitext" else ["words", "last_subtok"]
            for position in positions:
                drift.append({"step": step, "set": name, "position": position, "n": 3,
                              "drift": value, "norm_ratio": 1 - value, "cos_u": 0.1})  # fmt: skip
    pd.DataFrame(drift).to_csv(new / "drift.csv", index=False)

    rq1_report.main(["--root", str(tmp_path), "--last", "10"])

    runs = pd.read_csv(tmp_path / "rq1_runs.csv", dtype={"rotation": str}).set_index("rotation")
    assert set(runs.index) == {"-", "0"}
    assert runs.loc["0", "val_forget_last_subtok_drift"] == pytest.approx(0.25)  # last step
    assert runs.loc["0", "wikitext_words_norm_ratio"] == pytest.approx(0.75)
    assert pd.isna(runs.loc["-", "val_forget_last_subtok_drift"])
    summary = (tmp_path / "rq1_summary.md").read_text()
    assert "## Held-out and Wikitext drift after training" in summary
    assert "### last_subtok" in summary and "### words" in summary
