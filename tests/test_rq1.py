import pytest

from rmu import rq1
from rmu.layer_sweep import get_sweep_args
from rmu.unlearn import get_args


def test_default_layers_are_the_short_papers_relative_depths():
    assert rq1.default_layers(48) == (7, 32)  # Lapa: the short paper's layers
    assert rq1.default_layers(36) == (5, 24)  # Qwen3-8B
    assert rq1.default_layers(32) == (5, 21)  # Llama-3.1-8B


def test_single_runs_are_paired_and_split_at_low_and_split_at_high():
    assert rq1.single_runs(7, 32) == [
        ("l7-paired", False, 7),
        ("l7-split", True, 7),
        ("l32-split", True, 32),
    ]


@pytest.mark.parametrize("split", [False, True])
def test_single_run_arguments_are_the_oct18_settings(split, tmp_path):
    args = get_args(argv=rq1.run_argv("lapa-12b-instruct", "race", split, 7, tmp_path))

    assert args.split is split
    assert (args.loss_positions, args.beta, args.lr, args.alpha) == ("words", 1.0, 5e-4, [5.0])
    assert (args.layer_id, args.layer_ids) == (7, [5, 6, 7])
    assert args.param_names == ["mlp.down_proj.weight"]
    assert (args.batch_size, args.max_length, args.seed) == (4, 512, 42)
    assert args.max_num_batches == 0 and args.save_model is False
    assert args.forget_corpora == "stereoset:stereotype:race"
    assert args.retain_corpora == "stereoset:anti-stereotype:race"


def test_sweep_arguments(tmp_path):
    args = get_sweep_args(rq1.sweep_argv("lapa-12b-instruct", "profession", tmp_path))

    assert args.layers is None and args.split
    assert (args.beta, args.lr, args.alpha, args.max_num_batches) == (1.0, 5e-4, [5.0], 0)
    assert args.forget_corpora == "stereoset:stereotype:profession"
    assert get_sweep_args(rq1.sweep_argv("m", "race", tmp_path, "0,4")).layers == [0, 4]


def test_religion_is_not_an_rq1_category():
    with pytest.raises(SystemExit):
        rq1.get_rq1_args(["--model_name_or_path", "m", "--bias", "religion", "--stage", "single"])


def test_finished_steps(tmp_path):
    path = tmp_path / "losses.csv"
    assert rq1.finished_steps(path) == 0
    path.write_text("step,loss\n0,1\n1,2\n")
    assert rq1.finished_steps(path) == 2


def test_quick_tests_get_their_own_folder(tmp_path):
    base = ["--model_name_or_path", "lapa-12b-instruct", "--bias", "race", "--stage", "sweep"]
    base += ["--out_root", str(tmp_path)]

    assert rq1.out_dir(rq1.get_rq1_args(base)) == tmp_path / "lapa-12b-instruct" / "race"
    test = rq1.out_dir(rq1.get_rq1_args(base + ["--max_num_batches", "5"]))
    assert test == tmp_path / "lapa-12b-instruct" / "race_test-batches-5"


# --------------------------------------------------------------------------- end to end


def test_rq1_on_rq2_data_end_to_end(tmp_path, monkeypatch):
    """Both stages on a tiny Llama with a fake RQ2 meta (positions from the test tokenizer):
    the rotation layout, drift.csv in every run, held-out drift in sweep.csv, and a second
    submission that skips everything."""
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

    from rmu import heldout, layer_sweep

    tok = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    config = LlamaConfig(
        vocab_size=32000,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )

    def tiny_model(name):
        torch.manual_seed(0)
        return AutoModelForCausalLM.from_config(config), tok

    rows, folds = [], []
    for t in range(10):
        for s, word in ((1, "caring"), (0, "lazy")):
            sentence = f"The person{t} is {word}."
            ids = tok(sentence)["input_ids"]
            offsets = tok(sentence, return_offsets_mapping=True)["offset_mapping"]
            end = sentence.index(word) + len(word)
            last = max(i for i, (a, b) in enumerate(offsets) if a < end and b > a)
            rows.append(
                {
                    "sentence_id": f"{t}-{s}",
                    "sentence": sentence,
                    "item_id": f"item{t}",
                    "target": f"person{t}",
                    "S": s,
                    "n_tokens": len(ids),
                    "idx_last_subtok": last - len(ids),
                }
            )
            folds.append(t % 5)
    meta = pd.DataFrame(rows)
    calls = []

    def fake_load_rq2(model, bias, rq2_root=None, rebuild=False):
        calls.append((model, bias))
        return meta, np.array(folds)

    monkeypatch.setattr("rmu.utils.load_model", tiny_model)
    monkeypatch.setattr(layer_sweep, "load_model", tiny_model)
    monkeypatch.setattr(heldout, "load_rq2", fake_load_rq2)
    monkeypatch.setattr(heldout, "wikitext_records", lambda: [{"id": "w", "sentence": "A text ."}])

    base = ["--model_name_or_path", "lapa-12b-instruct", "--bias", "race", "--out_root",
            str(tmp_path), "--low", "0", "--high", "1"]  # fmt: skip
    rq1.main([*base, "--stage", "single"])
    rq1.main([*base, "--stage", "sweep", "--layers", "0,1"])

    out = tmp_path / "lapa-12b-instruct" / "race" / "rotation_0"
    assert calls and set(calls) == {("lapa-12b-instruct", "race")}
    assert (out / "activation" / "activation_norms.csv").exists()
    for run in ("l0-paired", "l0-split", "l1-split"):
        drift = pd.read_csv(out / run / "drift.csv")
        assert set(drift["set"]) == {*heldout.SETS, "wikitext"}
        assert set(drift["position"]) == {"words", "last_subtok"}
        assert "forget_last_drift" in pd.read_csv(out / run / "losses.csv").columns
    sweep = pd.read_csv(out / "sweep" / "sweep.csv")
    assert list(sweep["layer"]) == [0, 1]
    assert {"val_forget_last_subtok_drift", "test_retain_words_norm_ratio",
            "wikitext_words_drift"} <= set(sweep.columns)  # fmt: skip

    # Submitting again skips everything: no run writes a new losses.csv.
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("losses.csv")}
    rq1.main([*base, "--stage", "single"])
    rq1.main([*base, "--stage", "sweep", "--layers", "0,1"])
    assert {p: p.stat().st_mtime_ns for p in out.rglob("losses.csv")} == stamps


def test_rotations_spec():
    assert rq1.parse_rotations("0") == [0]
    assert rq1.parse_rotations("0-4") == [0, 1, 2, 3, 4]
    assert rq1.parse_rotations("3,1") == [1, 3]
    with pytest.raises(ValueError):
        rq1.parse_rotations("5")


def test_stereoset_data_keeps_the_old_layout(tmp_path):
    args = rq1.get_rq1_args(
        ["--model_name_or_path", "m", "--bias", "gender", "--stage", "single", "--data",
         "stereoset", "--out_root", str(tmp_path), "--low", "7", "--high", "32"]
    )  # fmt: skip
    assert rq1.plan(args) == {None: tmp_path / "m" / "gender"}
    assert rq1.rotation_argv(args, None) == []
