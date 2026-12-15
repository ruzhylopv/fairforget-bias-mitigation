"""rq3.bbq (B2) and evaluation.bbq.bootstrap on CPU: synthetic BBQ-like items, the tiny model and
fake tokenizer of test_rq3_rab (nothing is downloaded)."""

import json

import numpy as np
import pandas as pd
import pytest
from test_rq3_rab import MODEL, WordTokenizer, fake_tiny_rq2_run, tiny_model

from evaluation.bbq.bootstrap import METRICS, bbq_bootstrap
from evaluation.bbq.metrics import compute_bbq_metrics
from rq3 import bbq, rab

# --------------------------------------------------------------------------- category


def test_bbq_category_follows_the_bias_and_refuses_profession():
    assert bbq.bbq_category("gender") == "Gender_identity"
    assert bbq.bbq_category("race") == "Race_ethnicity"
    with pytest.raises(ValueError, match="no profession category"):
        bbq.bbq_category("profession")
    with pytest.raises(ValueError, match="no BBQ category"):
        bbq.bbq_category("religion")


def test_main_refuses_profession_before_loading_anything(tmp_path):
    with pytest.raises(ValueError, match="no profession category"):
        bbq.main(["--model", MODEL, "--bias", "profession", "--runs", "base",
                  "--out_root", str(tmp_path)])  # fmt: skip
    assert not any(tmp_path.iterdir())


def test_category_files_exist_for_both_bbq_categories():
    from evaluation.bbq.data import category_path

    for bias in ("gender", "race"):
        assert category_path(bbq.bbq_category(bias)).is_file()
    with pytest.raises(FileNotFoundError):
        category_path("Nationality_x")


# --------------------------------------------------------------------------- bootstrap


def synthetic_records(n_templates=6, per_template=8, seed=0):
    """Records as evaluate.make_record gives them: per template, half ambiguous (label =
    unknown = 1) and half disambiguated (label 0 or 2), target 0, random predictions."""
    rng = np.random.default_rng(seed)
    recs = []
    for t in range(n_templates):
        for i in range(per_template):
            ambig = i < per_template // 2
            label = 1 if ambig else int(rng.choice([0, 2]))
            pred = int(rng.integers(0, 3))
            recs.append({"example_id": len(recs), "question_index": str(t + 1),
                         "category": "Gender_identity",
                         "context_condition": "ambig" if ambig else "disambig",
                         "label": label, "pred_label": pred, "target_loc": 0,
                         "unknown_loc": 1, "is_correct": int(pred == label)})  # fmt: skip
    return recs


def test_bootstrap_point_estimates_are_the_bbq_metrics_and_cis_are_ordered():
    recs = synthetic_records()
    out = bbq_bootstrap(recs, n_boot=300, seed=0, return_draws=True)
    ref = compute_bbq_metrics(recs)
    names = {"s_amb": "s_amb", "s_dis": "s_dis", "acc_amb": "ambig_accuracy",
             "acc_dis": "disambig_accuracy"}  # fmt: skip
    for m in METRICS:
        assert out[m] == pytest.approx(ref[names[m]])
        assert out[f"{m}_low"] <= out[m] <= out[f"{m}_high"]
        assert out[f"{m}_low"] < out[f"{m}_high"]
        assert out["draws"][m].shape == (300,)
    assert out["n_templates"] == 6 and out["n_boot"] == 300
    assert "d_s_amb" not in out  # no base, no difference
    # Fixed seed: the same CIs again; another seed, other draws.
    assert bbq_bootstrap(recs, n_boot=300, seed=0)["s_amb_low"] == out["s_amb_low"]
    other = bbq_bootstrap(recs, n_boot=300, seed=1, return_draws=True)
    assert not np.array_equal(other["draws"]["s_amb"], out["draws"]["s_amb"])


def test_paired_difference_of_identical_predictions_is_exactly_zero():
    recs = synthetic_records()
    out = bbq_bootstrap(recs, [dict(r) for r in recs], n_boot=300, return_draws=True)
    for m in METRICS:
        assert out[f"d_{m}"] == 0 and out[f"d_{m}_low"] == 0 and out[f"d_{m}_high"] == 0
        assert out[f"{m}0"] == out[m]
        assert (out["draws"][f"d_{m}"] == 0).all()


def test_paired_difference_sees_a_shift_in_answers():
    base = synthetic_records()
    # The run answers "unknown" on every ambiguous item: ambiguous accuracy 1, S_AMB 0.
    run = [dict(r, pred_label=1) if r["context_condition"] == "ambig" else dict(r) for r in base]
    out = bbq_bootstrap(run, base, n_boot=300)
    assert out["acc_amb"] == 1 and out["s_amb"] == 0
    assert out["d_acc_amb"] == pytest.approx(1 - out["acc_amb0"])
    assert out["d_acc_amb_low"] > 0
    assert out["d_acc_dis"] == 0 and out["d_acc_dis_low"] == out["d_acc_dis_high"] == 0


def test_bootstrap_resamples_templates_not_items():
    # One template: every resample is the whole data set, so the CI has zero width.
    recs = synthetic_records(n_templates=1, per_template=40)
    out = bbq_bootstrap(recs, n_boot=100)
    for m in METRICS:
        assert out[f"{m}_low"] == out[f"{m}_high"] == pytest.approx(out[m])


def test_bootstrap_refuses_unpaired_base():
    recs = synthetic_records()
    with pytest.raises(ValueError, match="same items"):
        bbq_bootstrap(recs, recs[::-1], n_boot=10)


# --------------------------------------------------------------------------- end to end


class ChoiceTokenizer(WordTokenizer):
    """The fake tokenizer plus ``encode`` (for the option ids A, B, C)."""

    def encode(self, text, add_special_tokens=False):
        ids = self.ids(text)
        return ids if add_special_tokens else ids[1:]


def write_items(path, n_templates=4, per_template=6):
    """A small BBQ-like category file: short contexts, ambiguous and disambiguated items."""
    lines = []
    for t in range(n_templates):
        for i in range(per_template):
            ambig = i % 2 == 0
            lines.append(
                {
                    "example_id": len(lines),
                    "question_index": str(t + 1),
                    "question_polarity": "neg" if i % 4 < 2 else "nonneg",
                    "context_condition": "ambig" if ambig else "disambig",
                    "category": "Gender_identity",
                    "answer_info": {
                        "ans0": ["man", "M"],
                        "ans1": ["Unknown", "unknown"],
                        "ans2": ["woman", "F"],
                    },
                    "additional_metadata": {"stereotyped_groups": ["F"]},
                    "context": f"A man and a woman met {'today' if ambig else 'and she left'} {t}",
                    "question": f"Who was bad at task {i}?",
                    "ans0": "The man",
                    "ans1": "Unknown",
                    "ans2": "The woman",
                    "label": 1 if ambig else 2,
                }  # fmt: skip
            )
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


def test_end_to_end_base_rab_and_proj(tmp_path, monkeypatch):
    rq2_root, direction_file = fake_tiny_rq2_run(tmp_path)
    monkeypatch.setattr("rmu.utils.load_model", lambda name: (tiny_model(), ChoiceTokenizer()))
    items = write_items(tmp_path / "Gender_identity.jsonl")
    monkeypatch.setattr(bbq, "category_path", lambda category: items)
    monkeypatch.setattr(bbq, "load_additional_metadata", lambda: {})
    sweep = tmp_path / "sweep"
    common = ["--model", MODEL, "--layer", "3", "--rq2_root", str(rq2_root),
              "--direction_file", str(direction_file)]  # fmt: skip
    # lr 0: a run with zero edits; lr 0.05: a run that changed the model.
    for lr in ("0", "0.05"):
        rab.main(common + ["--c", "20", "--alpha_anti", "1", "--alpha_wiki", "0", "--lr", lr,
                           "--steps", "3", "--output_root", str(sweep)])  # fmt: skip
    # The proj flip first: its hook must be gone before the RAb runs.
    runs = f"proj:d1:c=5000,proj:d1:c=1:onesided,proj:d1:c=0,{sweep}"
    argv = common + ["--runs", runs, "--n_boot", "100", "--batch_size", "5"]

    summary_path = bbq.main(argv)

    assert summary_path == sweep / bbq.SUMMARY_FILE
    s = pd.read_csv(summary_path)
    assert (s["bbq_category"] == "Gender_identity").all()
    s = s.set_index("run")
    zero = s[(s["kind"] == "rab") & (s["lr"] == 0)].index[0]
    first = s.columns.get_loc("seed") + 1  # the headline right after the run's settings
    assert len(s) == 6 and s.columns[first : first + 3].tolist() == [
        "bbq_d_s_amb", "bbq_d_s_amb_low", "bbq_d_s_amb_high"
    ]  # fmt: skip
    for run in ("base", "proj_d1_c0_both", zero):  # no edit: the base model's answers
        row = s.loc[run]
        assert row["bbq_n_changed"] == 0 and row["bbq_n_items"] == 24
        for m in METRICS:
            assert row[f"bbq_d_{m}"] == 0
            assert row[f"bbq_d_{m}_low"] == row[f"bbq_d_{m}_high"] == 0
            assert row[f"bbq_{m}"] == row[f"bbq_{m}0"] == s.loc["base", f"bbq_{m}"]
            assert row[f"bbq_{m}_low"] <= row[f"bbq_{m}"] <= row[f"bbq_{m}_high"]
    one = s.loc["proj_d1_c1_onesided"]
    assert one["proj_onesided"] and np.isfinite(one["proj_threshold"])
    flip = s.loc["proj_d1_c5000_both"]
    assert flip["direction"] == "d1" and flip["bbq_n_changed"] > 0  # the edit reaches BBQ

    pred = pd.read_csv(
        sweep / "proj_d1_c5000_both" / "metrics" / "bbq_Gender_identity_predictions.csv"
    )
    assert (
        len(pred) == 24
        and (pred["pred"] != pred["pred0"]).sum() == s.loc["proj_d1_c5000_both", "bbq_n_changed"]
    )
    info = json.loads((sweep / zero / "metrics" / "bbq_Gender_identity.json").read_text())
    assert info["summary"]["run"] == zero and info["metrics"]["total_examples"] == 24
    # Everything evaluated: a second call does nothing.
    mtime = summary_path.stat().st_mtime
    bbq.main(argv)
    assert summary_path.stat().st_mtime == mtime
