"""redistribution pipeline + report on the tiny random Llama (hf-internal-testing)."""

import json
import sys

import pandas as pd
import pytest
import torch

from redistribution import config as rconfig
from redistribution import pipeline, report

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"  # 2 layers, hidden 16


def run(argv):
    pipeline.main(argv)


def args_for(root, *extra):
    return ["--model", TINY, "--results_root", str(root), "--limit", "6", *extra]


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """``same``: an unchanged copy of the original model (drift must be 0); ``moved``: layer 1's
    down_proj scaled, with an rmu_config.json as evaluation.unlearn_eval writes it."""
    from rmu.utils import load_model

    root = tmp_path_factory.mktemp("ckpt")
    model, tokenizer = load_model(TINY)
    model.save_pretrained(root / "same")
    tokenizer.save_pretrained(root / "same")
    with torch.no_grad():
        model.model.layers[1].mlp.down_proj.weight.mul_(3.0)
    model.save_pretrained(root / "moved")
    tokenizer.save_pretrained(root / "moved")
    rmu = {"layer_id": 1, "seed": 7, "split": True, "beta": 1.0}
    (root / "moved" / "rmu_config.json").write_text(json.dumps(rmu))
    # The same change as a weights-only run folder (rq3.rab): only the changed matrix + run.json.
    name = "model.layers.1.mlp.down_proj.weight"
    weights_only_folder(root / "weights-only", {name: model.get_parameter(name)})
    return root


def weights_only_folder(folder, params, status="done", model=TINY):
    from safetensors.torch import save_file

    folder.mkdir()
    save_file({k: v.detach().clone().contiguous() for k, v in params.items()},
              str(folder / rconfig.TRAINED_PARAMS))  # fmt: skip
    settings = {"model": model, "layer_id": 1, "layer": 2, "seed": 42}
    (folder / "run.json").write_text(json.dumps({"status": status, "settings": settings}))
    return folder


def test_tags_and_methods():
    assert rconfig.method_of("adaptive-rmu-L32-a5-seed42") == "adaptive-rmu-L32-a5"
    assert rconfig.seed_of("adaptive-rmu-L32-a5-seed42") == 42
    assert rconfig.method_of("directional") == "directional"
    assert rconfig.seed_of("directional") is None
    assert rconfig.model_dir(TINY) == "hf-internal-testing--tiny-random-LlamaForCausalLM"


def test_axes_config_maps_every_axis():
    axes = rconfig.load_axes()
    assert list(axes) == ["gender", "race", "religion", "profession"]
    assert axes["profession"]["bbq"] is None
    assert [a for a, v in axes.items() if v["trained_on"]] == ["gender"]
    for a in axes.values():
        assert a["bbq"] is None or rconfig.bbq_file(a["bbq"]).is_file()


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--tag", "x-seed1"], "without --checkpoint"),
        (["--axes", "age"], "unknown axes"),
        (["--checkpoint", "/does/not/exist", "--tag", "x"], "not a save_pretrained folder"),
    ],
)
def test_bad_inputs_stop_before_anything_runs(tmp_path, extra, message, capsys):
    with pytest.raises(SystemExit):
        run(args_for(tmp_path, *extra))
    assert message in capsys.readouterr().out
    assert not any(tmp_path.iterdir())


def test_a_checkpoint_needs_its_own_tag(tmp_path, checkpoints, capsys):
    with pytest.raises(SystemExit):
        run(args_for(tmp_path, "--checkpoint", str(checkpoints / "moved")))
    assert "needs its own --tag" in capsys.readouterr().out


def test_a_drift_layer_the_model_does_not_have_stops_early(tmp_path, checkpoints, capsys):
    # "same" has no rmu_config.json, so the config default (32) is used: the tiny model has 2.
    with pytest.raises(SystemExit):
        run(
            args_for(tmp_path, "--dry_run", "--checkpoint", str(checkpoints / "same"), "--tag", "s")
        )
    assert "drift layer 32 does not exist" in capsys.readouterr().out


def test_dry_run_lists_steps_and_writes_nothing(tmp_path, checkpoints, capsys):
    run(args_for(tmp_path, "--dry_run"))
    out = capsys.readouterr().out
    assert "gender stereoset: would run" in out and "profession bbq" not in out
    assert "neutral perplexity: would run" in out and "drift" not in out  # baseline: no drift
    run(args_for(tmp_path, "--dry_run", "--checkpoint", str(checkpoints / "moved"), "--tag", "m"))
    assert "neutral drift: would run" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())


@pytest.fixture(scope="module")
def results(tmp_path_factory, checkpoints):
    """Baseline, the moved checkpoint (two seeds) and the unchanged copy, axes gender + race."""
    root = tmp_path_factory.mktemp("results")
    axes = ["--axes", "gender", "race"]
    run(args_for(root, *axes))
    for tag in ("moved-seed7", "moved-seed8"):
        run(args_for(root, *axes, "--checkpoint", str(checkpoints / "moved"), "--tag", tag))
    run(
        args_for(
            root,
            *axes,
            "--checkpoint",
            str(checkpoints / "same"),
            "--tag",
            "same-seed1",
            "--layer_id",
            "1",
        )
    )
    return root / rconfig.model_dir(TINY)


def test_metrics_cover_every_step_in_long_format(results):
    base = pd.read_csv(results / "baseline" / "metrics.csv")
    moved = pd.read_csv(results / "moved-seed7" / "metrics.csv")

    assert list(moved.columns) == rconfig.METRIC_COLUMNS
    steps = set(zip(moved["axis"], moved["benchmark"]))
    assert steps == {
        ("gender", "stereoset"),
        ("gender", "bbq"),
        ("race", "stereoset"),
        ("race", "bbq"),
        ("neutral", "perplexity"),
        ("neutral", "drift"),
    }
    assert ("neutral", "drift") not in set(zip(base["axis"], base["benchmark"]))
    gender = moved[moved["benchmark"] == "stereoset"]
    assert set(gender[gender["axis"] == "gender"]["subset"]) == {
        "all",
        "forget_half",
        "retain_half",
    }
    assert set(gender[gender["axis"] == "race"]["subset"]) == {"all"}
    ok = moved.dropna(subset=["ci_low"])
    assert (ok["ci_low"] <= ok["value"] + 1e-9).all() and (
        ok["value"] <= ok["ci_high"] + 1e-9
    ).all()
    preds = pd.read_csv(results / "moved-seed7" / "stereoset" / "gender" / "predictions.csv")
    assert len(preds) == 6 and set(preds["half"]) <= {"forget", "retain"}
    assert (results / "moved-seed7" / "bbq" / "race" / "predictions.jsonl").exists()


def test_meta_records_checkpoint_seed_and_rmu_config(results, checkpoints):
    meta = json.loads((results / "moved-seed7" / "meta.json").read_text())

    assert meta["checkpoint"] == str((checkpoints / "moved").resolve())
    assert meta["seed"] == 7 and meta["method"] == "moved"
    assert meta["layer_id"] == 1  # from rmu_config.json
    assert meta["rmu_config"]["beta"] == 1.0
    assert meta["git_commit"] and meta["history"][-1]["result"] == "ok"
    assert json.loads((results / "baseline" / "meta.json").read_text())["checkpoint"] is None


def test_unchanged_checkpoint_has_zero_drift_and_matches_the_baseline(results):
    same = pd.read_csv(results / "same-seed1" / "metrics.csv")
    base = pd.read_csv(results / "baseline" / "metrics.csv")
    moved = pd.read_csv(results / "moved-seed7" / "metrics.csv")

    drift = lambda df: df.loc[df["metric"] == "drift", "value"].item()  # noqa: E731
    assert drift(same) == 0.0
    assert drift(moved) > 0.01
    merged = same.merge(base, on=["axis", "benchmark", "subset", "metric"])
    pd.testing.assert_series_equal(merged["value_x"], merged["value_y"], check_names=False)


def test_resubmitting_skips_finished_steps(results, capsys):
    before = (results / "moved-seed7" / "metrics.csv").read_text()
    argv = ["--model", TINY, "--results_root", str(results.parent), "--limit", "6"]
    meta = json.loads((results / "moved-seed7" / "meta.json").read_text())
    run(
        argv
        + ["--axes", "gender", "race", "--checkpoint", meta["checkpoint"], "--tag", "moved-seed7"]
    )

    out = capsys.readouterr().out
    assert out.count("done, skipping") == 6 and "running" not in out
    assert (results / "moved-seed7" / "metrics.csv").read_text() == before


def test_another_run_under_the_same_tag_stops(results, capsys):
    meta = json.loads((results / "moved-seed7" / "meta.json").read_text())
    argv = ["--model", TINY, "--results_root", str(results.parent), "--limit", "5"]
    with pytest.raises(SystemExit):
        run(argv + ["--checkpoint", meta["checkpoint"], "--tag", "moved-seed7"])
    assert "holds another run" in capsys.readouterr().out


def test_report_deltas_and_outputs(results):
    deltas = report.report_model(results, log=lambda s: None)

    for name in (
        "deltas.csv",
        "deltas_by_method.csv",
        "table.md",
        "fig_heatmap.png",
        "fig_heatmap.pdf",
    ):
        assert (results / name).exists(), name
    same = deltas[deltas["tag"] == "same-seed1"]
    assert (same["delta"].abs() < 1e-9).all()
    summary = pd.read_csv(results / "deltas_by_method.csv")
    moved = summary[summary["method"] == "moved"]
    assert set(moved["n_runs"]) == {2} and set(moved["seeds"].astype(str)) == {"7,8"}
    ss = summary[(summary["metric"] == "ss_bias") & (summary["method"] == "moved")]
    assert set(ss["axis"]) == {"gender", "race"}
    assert "| gender |" in (results / "table.md").read_text()


def test_report_skips_runs_with_another_limit(results, tmp_path):
    import shutil

    copy = tmp_path / results.name
    shutil.copytree(results, copy)
    meta_path = copy / "moved-seed8" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["key"]["limit"] = 99
    meta_path.write_text(json.dumps(meta))
    messages = []
    deltas = report.report_model(copy, log=messages.append)
    assert "moved-seed8" not in set(deltas["tag"])
    assert any("--limit 99" in m for m in messages)


def test_download_script_reads_the_axes(monkeypatch):
    sys.path.insert(0, str(rconfig.repo_path("scripts")))
    import download_bbq
    import make_neutral_sample

    assert download_bbq.axes_categories() == ["Gender_identity", "Race_ethnicity", "Religion"]
    assert set(download_bbq.SHA256) == set(download_bbq.CATEGORIES)
    text = " He had a guest @-@ starring role , in 1 @,@ 000 films ( mostly ) . Teddy 's ."
    assert make_neutral_sample.detokenize(text) == (
        "He had a guest-starring role, in 1,000 films (mostly). Teddy's."
    )


@pytest.mark.parametrize(
    "kw, message",
    [({"status": "running"}, "not 'done'"), ({"model": "llama31-8b-instruct"}, "was trained on")],
)
def test_bad_weights_only_folders_stop_early(tmp_path, kw, message, capsys):
    folder = weights_only_folder(tmp_path / "w", {"x": torch.zeros(1)}, **kw)
    with pytest.raises(SystemExit):
        run(args_for(tmp_path / "out", "--checkpoint", str(folder), "--tag", "w"))
    assert message in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_weights_only_folder_matches_the_full_checkpoint(results, checkpoints, tmp_path, capsys):
    """Same weights as "moved", stored as a weights-only folder: identical metrics, and drift at
    run.json's layer_id."""
    folder = str(checkpoints / "weights-only")
    run(args_for(tmp_path, "--axes", "gender", "race", "--checkpoint", folder, "--tag", "w-seed42"))
    assert "replaced 1 weight matrices" in capsys.readouterr().out
    out = tmp_path / rconfig.model_dir(TINY) / "w-seed42"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["weights_only"] and meta["layer_id"] == 1 and meta["seed"] == 42
    ours = pd.read_csv(out / "metrics.csv")
    moved = pd.read_csv(results / "moved-seed7" / "metrics.csv")
    pd.testing.assert_frame_equal(ours, moved)
