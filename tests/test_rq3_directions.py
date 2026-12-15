"""rq3.common (rotations, layers) and rq3.directions on tiny planted data (CPU)."""

import json

import numpy as np
import pandas as pd
import pytest

from probing import io
from probing.io import META_COLUMNS
from probing.probe import outer_folds, save_folds
from rmu.config import repo_path
from rq3 import common, directions

MODEL = "lapa-12b-instruct"  # in config/rq3/layers.yaml: layer 20 of 48
N_TARGETS, PAIRS_PER_TARGET, HIDDEN = 20, 8, 16


# --------------------------------------------------------------------------- rotations


def test_rotation_rule_is_test_r_val_next_train_rest():
    assert common.rotation_folds(0) == {"train": [2, 3, 4], "val": 1, "test": 0}
    assert common.rotation_folds(4) == {"train": [1, 2, 3], "val": 0, "test": 4}
    for bad in (-1, 5, 1.0):
        with pytest.raises(ValueError):
            common.rotation_folds(bad)


def test_rotation_masks_partition_the_rows_and_every_fold_is_held_out_once():
    folds = np.repeat(np.arange(5), 4)
    held_out = np.zeros(len(folds), int)
    for r in range(5):
        m = common.rotation_masks(folds, r)
        assert ((m["train"].astype(int) + m["val"] + m["test"]) == 1).all()
        held_out += m["test"]
    assert (held_out == 1).all()


def test_decoder_layer_id_is_hidden_states_index_minus_one():
    assert common.decoder_layer_id(20) == 19
    with pytest.raises(ValueError):
        common.decoder_layer_id(0)


# --------------------------------------------------------------------------- layers


def test_layer_config_follows_the_rule_on_committed_rq2_gender_summaries():
    cfg = common.layers_config()
    assert cfg["chosen_on"] == "gender" and cfg["position"] == directions.POSITION
    fixed = io.report_config()["fixed_depth"]
    for model, entry in cfg["models"].items():
        s = pd.read_csv(repo_path(f"results/rq2/gender/{model}/summary.csv"))
        acc = s[s["position"] == "last_subtok"].set_index("layer")["acc_pair"]
        rule = common.plateau_layer(acc)
        assert rule["peak"] == entry["peak"]["layer"]
        assert acc[entry["layer"]] == pytest.approx(entry["acc_at_layer"], abs=5e-4)
        if model == fixed["chosen_on"]["model"]:
            # lapa keeps RQ2's pre-registered layer (rule on the final summary: 21).
            assert entry["layer"] == fixed["layer"] and entry["n_layers"] == fixed["n_layers"]
        else:
            assert entry["layer"] == rule["layer"]
            assert tuple(entry["plateau"]) == rule["plateau"]


def test_rq3_layer_lookup():
    assert common.rq3_layer("qwen3-8b") == 19
    with pytest.raises(ValueError, match="no RQ3 layer"):
        common.rq3_layer("mamay-12b-it")


# --------------------------------------------------------------------------- planted data


def fake_meta(seed=0):
    """Full RQ2 meta: N_TARGETS targets x PAIRS_PER_TARGET pairs, stereotype first."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(N_TARGETS):
        for i in range(PAIRS_PER_TARGET):
            after = bool(rng.random() < 0.3)
            for s in (1, 0):
                rows.append(
                    {
                        "row": len(rows),
                        "sentence_id": f"t{t}-{i}-{s}",
                        "item_id": f"t{t}-{i}",
                        "split": "test",
                        "bias_type": "gender",
                        "target": f"target{t}",
                        "S": s,
                        "sentence": f"sentence {t} {i} {s}",
                        "word": "w",
                        "n_tokens": 6,
                        "idx_first_diff": -3,
                        "idx_last_subtok": -3,
                        "n_word_tokens": 1,
                        "target_after_word": after,
                        "ends_with_punct": True,
                        "ell": -5.0,
                        "model": MODEL,
                    }
                )
    return pd.DataFrame(rows, columns=META_COLUMNS)


def planted(meta, delta=2.0, offset=3.0, seed=0, low_scale=0.5):
    """Gaussian X plus (offset + delta * (S - 1/2)) * u, u in the first 4 dims; the other dims
    are pure noise with raw scales from ``low_scale`` to 1. Returns (X, u).

    A very small ``low_scale`` makes d1 = unit(w' / s) follow the low-variance noise dims (see
    test_d1_follows_low_variance_dims): the unscaled weight multiplies them by 1 / s.
    """
    rng = np.random.default_rng(seed)
    y = meta["S"].to_numpy()
    u = directions.unit(rng.standard_normal(HIDDEN) * (np.arange(HIDDEN) < 4))
    X = rng.standard_normal((len(meta), HIDDEN))
    X += (offset + delta * (y - 0.5))[:, None] * u
    scale = np.ones(HIDDEN)
    scale[4:] = np.logspace(np.log10(low_scale), 0, HIDDEN - 4)
    return X * scale, u


@pytest.fixture(scope="module")
def rotation0():
    meta = fake_meta()
    X, u = planted(meta)
    folds = outer_folds(meta)
    arrays, checks, info = directions.compute_rotation(X, meta, folds, 0, grid=(0.01, 1.0))
    return meta, X, u, folds, arrays, checks.set_index("direction"), info


def test_directions_are_unit_float32_and_d1_d2_find_the_planted_direction(rotation0):
    _, _, u, _, arrays, checks, _ = rotation0
    assert arrays["d1"].dtype == arrays["d2"].dtype == arrays["d0"].dtype == np.float32
    assert arrays["d0"].shape == (len(directions.D0_SEEDS), HIDDEN)
    for d in (arrays["d1"], arrays["d2"], *arrays["d0"]):
        assert np.linalg.norm(d) == pytest.approx(1, abs=1e-6)
    assert arrays["d1"] @ u > 0.9 and arrays["d2"] @ u > 0.9  # sign rule: toward stereotype
    assert checks.loc["d1", "cos_d2"] == pytest.approx(arrays["d1"] @ arrays["d2"], abs=1e-6)
    assert (checks["train_gap"][["d1", "d2"]] > 0).all()


def test_checks_read_the_planted_geometry(rotation0):
    _, _, _, _, _, checks, _ = rotation0
    d2 = checks.loc["d2"]
    # Along u: stereotype at offset + 1, anti at offset - 1, so the anti share is ~2/4.
    assert d2["val_anti_share"] == pytest.approx(0.5, abs=0.15)
    assert d2["val_gap"] == pytest.approx(d2["val_mean_stereo"] - d2["val_mean_anti"])
    assert d2["val_acc_pair"] > 0.8 and d2["test_acc_pair"] > 0.8
    d0 = checks[checks.index.str.startswith("d0")]
    assert d0["test_acc_pair"].mean() < 0.8


def test_d1_pairwise_accuracy_equals_the_refit_probe_s(rotation0):
    # The probe's z is a positive multiple of d1^T h plus a constant: same pair order.
    _, _, _, _, _, checks, info = rotation0
    assert checks.loc["d1", "test_acc_pair"] == pytest.approx(checks.loc["d1", "probe_acc_pair"])
    assert checks.loc["d1", "probe_C"] == info["C"]
    assert np.isnan(checks.loc["d2", "probe_acc_pair"])


def test_directions_never_see_validation_or_held_out_rows(rotation0):
    meta, X, _, folds, arrays, _, _ = rotation0
    m = common.rotation_masks(folds, 0)
    X2 = X.copy()
    rng = np.random.default_rng(99)
    X2[~m["train"]] = rng.standard_normal(X2[~m["train"]].shape) * 1e3
    again, _, _ = directions.compute_rotation(X2, meta, folds, 0, grid=(0.01, 1.0))
    for key in ("d1", "d2", "d0"):
        np.testing.assert_array_equal(again[key], arrays[key])


def test_random_directions_depend_only_on_seed_and_size():
    a = directions.random_directions(HIDDEN, (0, 1))
    np.testing.assert_array_equal(a, directions.random_directions(HIDDEN, (0, 1)))
    assert not np.allclose(a[0], a[1])


def test_orient_flips_toward_positive_mean_gap():
    deltas = np.array([[1.0, 0.0], [2.0, 0.0]])
    np.testing.assert_array_equal(directions.orient(np.array([-1.0, 0.0]), deltas), [1.0, 0.0])
    with pytest.raises(ValueError, match="both rows"):
        directions.pair_deltas(np.zeros((4, 2)), [True, False, True, True])


# --------------------------------------------------------------------------- CLI


def fake_rq2_run(root):
    """A fake RQ2 run for MODEL: meta, folds.csv, acts/run.json and the RQ3 layer's file."""
    rq2 = io.run_paths(MODEL, "gender", root=root)
    meta = fake_meta()
    io.save_meta(meta, rq2)
    folds = outer_folds(meta)
    save_folds(meta, folds, rq2.probes)
    X, _ = planted(meta)
    io.save_layer(X, rq2, "last_subtok", common.rq3_layer(MODEL), dtype="float32")
    rq2.acts.mkdir(parents=True, exist_ok=True)
    (rq2.acts / "run.json").write_text(json.dumps({"n_hidden_states": 49}))
    return rq2


def test_cli_writes_npz_checks_and_run_json(tmp_path):
    rq2_root, rq3_root = tmp_path / "rq2", tmp_path / "rq3"
    fake_rq2_run(rq2_root)
    argv = ["--model", MODEL, "--rq2_root", str(rq2_root), "--root", str(rq3_root)]
    directions.main(argv + ["--rotations", "0-1", "--n_jobs", "1"])

    paths = common.rq3_paths(MODEL, "gender", root=rq3_root)
    with np.load(paths.directions(1)) as f:
        assert int(f["layer"]) == 20 and int(f["rotation"]) == 1
        assert f["folds_train"].tolist() == [0, 3, 4] and int(f["fold_val"]) == 2
        assert f["d0"].shape == (5, HIDDEN) and f["d1"].dtype == np.float32
        assert str(f["model"]) == MODEL and str(f["position"]) == "last_subtok"
    summary = pd.read_csv(paths.checks_summary)
    assert sorted(summary["rotation"].unique()) == [0, 1]
    assert len(summary) == 2 * (2 + len(directions.D0_SEEDS))
    assert pd.read_csv(paths.checks(0))["direction"].tolist()[:2] == ["d1", "d2"]
    run = json.loads(paths.run_json.read_text())
    assert run["steps"]["directions"]["rotations"]["1"]["folds"]["test"] == 1

    # Done rotations are skipped; --force refits one and replaces only its rows.
    before = paths.directions(1).stat().st_mtime_ns
    directions.main(argv + ["--rotations", "1", "--n_jobs", "1"])
    assert paths.directions(1).stat().st_mtime_ns == before
    directions.main(argv + ["--rotations", "1", "--n_jobs", "1", "--force"])
    assert paths.directions(1).stat().st_mtime_ns != before
    again = pd.read_csv(paths.checks_summary)
    assert len(again) == len(summary)


def test_dry_run_writes_nothing(tmp_path):
    rq2_root, rq3_root = tmp_path / "rq2", tmp_path / "rq3"
    fake_rq2_run(rq2_root)
    directions.main(
        ["--model", MODEL, "--rq2_root", str(rq2_root), "--root", str(rq3_root), "--dry_run"]
    )
    assert not rq3_root.exists()


def test_d1_follows_low_variance_dims_and_rel_proj_shows_it():
    # w_raw = w' / s: noise dims with tiny raw spread get large raw weights. The separation
    # along d1 stays good; what shrinks is the share of the activation along d1.
    meta = fake_meta()
    folds = outer_folds(meta)
    out = {}
    for low in (0.5, 0.01):
        X, u = planted(meta, low_scale=low)
        arrays, checks, _ = directions.compute_rotation(X, meta, folds, 0, grid=(0.01, 1.0))
        out[low] = (float(arrays["d1"] @ u), checks.set_index("direction").loc["d1"])
    assert out[0.5][0] > 0.9 > out[0.01][0]
    assert out[0.01][1]["val_rel_proj_stereo"] < 0.5 * out[0.5][1]["val_rel_proj_stereo"]
