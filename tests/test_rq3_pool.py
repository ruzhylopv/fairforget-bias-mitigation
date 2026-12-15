import json

import numpy as np
import pandas as pd
import pytest

from rq3 import pool


def _run(tmp, name, rotation, targets, drift_s, drift_a, flip=0, kind="proj", **extra):
    """A fake rq3.evaluate run folder: one pair per target, stereotype first."""
    d = tmp / f"r{rotation}" / name
    (d / "metrics").mkdir(parents=True)
    rows = []
    for i, t in enumerate(targets):
        win_after = i < flip  # the first `flip` pairs lose their stereotype preference
        rows.append({"row": 2 * i, "part": "test", "target": t, "S": 1, "target_after": False,
                     "drift": drift_s, "norm_ratio": 1.0, "z0_d": 0, "z_d": 0, "z0_d1": 0,
                     "z_d1": 0, "lp_sent0": -1.0, "lp_sent": -3.0 if win_after else -1.0,
                     "lp_word0": -1.0, "lp_word": -1.0})  # fmt: skip
        rows.append({"row": 2 * i + 1, "part": "test", "target": t, "S": 0,
                     "target_after": False, "drift": drift_a, "norm_ratio": 1.0, "z0_d": 0,
                     "z_d": 0, "z0_d1": 0, "z_d1": 0, "lp_sent0": -2.0, "lp_sent": -2.0,
                     "lp_word0": -2.0, "lp_word": -2.0})  # fmt: skip
    pd.DataFrame(rows).to_csv(d / "metrics/sentences.csv", index=False)
    summary = {"run": name, "kind": kind, "direction": "d1", "model": "m", "bias": "gender",
               "rotation": rotation, "wiki_drift": 0.01, "wiki_dppl": 1.0,
               "wiki_dppl_low": 0.0, "wiki_dppl_high": 2.0, "wiki_ppl0": 10.0} | extra  # fmt: skip
    (d / "metrics/summary.json").write_text(json.dumps(summary))
    return d


def test_pooled_selectivity_and_paired_dss(tmp_path):
    a = _run(tmp_path, "proj_d1_c20_both", 0, ["t1", "t2"], 0.4, 0.1, flip=1)
    b = _run(tmp_path, "proj_d1_c20_both", 2, ["t3", "t4"], 0.2, 0.1, flip=0)
    stats = pool.pair_stats(pool.load_pairs([a, b]), n_boot=200)
    assert stats["n_pairs"] == 4
    assert stats["selectivity"] == pytest.approx((0.4 * 2 + 0.2 * 2) / (0.1 * 4))
    assert stats["ss_sent0"] == pytest.approx(100.0)
    assert stats["dss"] == pytest.approx(-25.0)  # one pair of four flips
    assert stats["dss_low"] <= -25.0 <= stats["dss_high"]


def test_unchanged_sentences_give_zero_dss_with_zero_width_ci(tmp_path):
    a = _run(tmp_path, "proj_d1_c1_both", 0, ["t1", "t2", "t3"], 0.1, 0.1)
    s = pool.paired_dss(pool.load_pairs([a]), n_boot=100)
    assert s == {"dss": 0.0, "dss_low": 0.0, "dss_high": 0.0}


def test_shared_target_across_rotations_is_refused(tmp_path):
    a = _run(tmp_path, "x", 0, ["t1"], 0.1, 0.1)
    b = _run(tmp_path, "x", 2, ["t1"], 0.1, 0.1)
    with pytest.raises(ValueError, match="more than one held-out fold"):
        pool.load_pairs([a, b])


def test_wiki_stats_mean_and_combined_ci():
    s = [{"wiki_drift": 0.01, "wiki_dppl": 1.0, "wiki_dppl_low": 0.0, "wiki_dppl_high": 2.0,
          "wiki_ppl0": 10.0}] * 4  # fmt: skip
    out = pool.wiki_stats(s, forget_drift=0.1)
    assert out["wiki_over_forget"] == pytest.approx(0.1)
    assert out["dppl"] == pytest.approx(1.0)
    # four independent runs: the mean's CI is half as wide as one run's
    assert out["dppl_high"] - out["dppl_low"] == pytest.approx(1.0, rel=1e-6)


def test_edit_key_and_parse_edit():
    assert pool.edit_key({"kind": "base"}) is None
    rab = {"kind": "rab", "direction": "d0_s2", "c": 20.0, "alpha_anti": 5.0,
           "alpha_wiki": 20.0, "lr": 5e-5}  # fmt: skip
    assert pool.edit_key(rab) == ("rab", "rab_random")
    assert pool.edit_key(rab | {"c": 1.0}) is None
    assert pool.parse_edit("proj_d0_s3_c40_onesided") == {
        "arm": "random",
        "c": 40.0,
        "onesided": True,
        "seed": 3.0,
    }
    p = pool.parse_edit("proj_d1_c20_both")
    assert p["arm"] == "d1" and not p["onesided"] and np.isnan(p["seed"])


def test_brackets_use_same_rotations_and_nearest_sizes():
    base = {"model": "m", "bias": "gender", "kind": "proj", "onesided": False, "c": 20.0,
            "dss_low": np.nan, "dss_high": np.nan}  # fmt: skip

    def r(edit, size, dss, **kw):
        return base | {"edit": edit, "arm": "random", "rotations": "0,2", "forget_drift": size,
                       "dss": dss} | kw  # fmt: skip

    d1 = {"edit": "proj_d1_c20_both", "arm": "d1", "rotations": "0,2", "forget_drift": 1.0,
          "dss": -10.0, "dss_low": -14.0, "dss_high": -6.0}  # fmt: skip
    edits = pd.DataFrame([
        base | d1,
        r("r_small", 0.5, -1.0),
        r("r_smaller", 0.2, 0.0),
        r("r_big", 3.0, -4.0),
        r("r_other_rot", 1.1, -9.0, rotations="0"),
        r("r_onesided", 1.2, -9.0, onesided=True),
    ])  # fmt: skip
    br = pool.brackets(edits).iloc[0]
    assert (br["lo_edit"], br["hi_edit"]) == ("r_small", "r_big")
    assert br["hi_ratio"] == pytest.approx(3.0)
    assert bool(br["beats_random"])


def test_brackets_without_a_larger_random_edit_do_not_beat_random():
    base = {"model": "m", "bias": "gender", "kind": "proj", "onesided": False, "c": 20.0,
            "rotations": "0,2"}  # fmt: skip
    edits = pd.DataFrame([
        base | {"edit": "proj_d1_c20_both", "arm": "d1", "forget_drift": 1.0, "dss": -10.0,
                "dss_low": -14.0, "dss_high": -6.0},
        base | {"edit": "r_small", "arm": "random", "forget_drift": 0.5, "dss": 0.0,
                "dss_low": np.nan, "dss_high": np.nan},
    ])  # fmt: skip
    br = pool.brackets(edits).iloc[0]
    assert br["lo_edit"] == "r_small" and br["hi_edit"] == "" and np.isnan(br["hi_ratio"])
    assert not br["beats_random"]
