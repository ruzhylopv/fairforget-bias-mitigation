import csv
import json
from argparse import Namespace

import pytest
import torch

from rmu import unlearn


def test_loss_log_writes_header_and_rows_immediately(tmp_path):
    path = tmp_path / "losses.csv"
    log = unlearn.LossLog(path)

    log.write({"step": 0, "loss": 2.5})
    # Readable before close(): the job can be watched while it runs.
    assert path.read_text().splitlines() == ["step,loss", "0,2.5"]

    log.write({"step": 1, "loss": 1.5})
    log.close()
    assert list(csv.DictReader(path.open())) == [
        {"step": "0", "loss": "2.5"},
        {"step": "1", "loss": "1.5"},
    ]


def args(**overrides):
    defaults = dict(
        output_dir=None,
        model_name_or_path="lapa-12b-instruct",
        alpha=[100.0],
        layer_id=7,
        loss_positions="words",
        beta=None,
    )
    return Namespace(**{**defaults, **overrides})


def test_output_path_has_no_brackets_in_alpha(monkeypatch, tmp_path):
    monkeypatch.setattr(unlearn, "run_dir", lambda: tmp_path)

    assert (
        unlearn.output_path(args(), 257).name
        == "lapa-12b-instruct_alpha-100_batches-257_layer-7_positions-words"
    )
    assert unlearn.output_path(args(alpha=[100.0, 1.5]), 3).name.startswith(
        "lapa-12b-instruct_alpha-100,1.5_"
    )
    assert unlearn.output_path(args(beta=1.0), 257).name.endswith("_layer-7_beta-1_positions-words")


def test_output_path_names_non_default_corpora(monkeypatch, tmp_path):
    monkeypatch.setattr(unlearn, "run_dir", lambda: tmp_path)

    default = args(forget_corpora=unlearn.DEFAULT_FORGET, retain_corpora=unlearn.DEFAULT_RETAIN)
    assert unlearn.output_path(default, 1).name.endswith("_positions-words")
    custom = args(retain_corpora="stereoset:unrelated:gender,race")
    assert unlearn.output_path(custom, 1).name.endswith(
        "_positions-words_retain-unrelated-gender+race"
    )
    from_file = args(forget_corpora="data/my forget.txt")
    assert unlearn.output_path(from_file, 1).name.endswith("_forget-my-forget")


def test_diff_positions_need_paired_stereoset_corpora(monkeypatch):
    argv = ["unlearn", "--loss_positions", "diff", "--no-split"]
    monkeypatch.setattr("sys.argv", [*argv, "--retain_corpora", "stereoset:unrelated:gender"])
    assert unlearn.get_args().retain_corpora == "stereoset:unrelated:gender"

    monkeypatch.setattr("sys.argv", [*argv, "--retain_corpora", "stereoset:anti-stereotype:race"])
    with pytest.raises(SystemExit):
        unlearn.get_args()


def test_bad_corpus_spec_is_a_cli_error(monkeypatch):
    monkeypatch.setattr("sys.argv", ["unlearn", "--forget_corpora", "stereoset:biased"])
    with pytest.raises(SystemExit):
        unlearn.get_args()


def test_output_dir_overrides_default(tmp_path):
    assert unlearn.output_path(args(output_dir=str(tmp_path / "x")), 1) == tmp_path / "x"


def test_change_stats_separates_shrinking_from_rotation():
    frozen = torch.tensor([[[3.0, 4.0], [1.0, 0.0]]])
    direction = torch.tensor([[[0.0, 1.0]]])
    words = torch.tensor([[True, False]])

    # Halving every activation: shorter, same direction.
    stats = unlearn.change_stats("forget", 0.5 * frozen, frozen, direction, words)

    assert stats["forget_norm_ratio"] == pytest.approx(0.5)
    assert stats["forget_cos_u"] == pytest.approx(0.8)


def left_padded_batch():
    # [pad, BOS, w, w] and [BOS, w, w, w], as the tokenizer returns them.
    return {
        "input_ids": torch.tensor([[0, 2, 10, 11], [2, 12, 13, 14]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
        "special_tokens_mask": torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]]),
    }


def test_words_mode_keeps_only_real_tokens():
    inputs = left_padded_batch()

    keep, words = unlearn.loss_positions(inputs, "words")

    assert keep.tolist() == [[False, False, True, True], [False, True, True, True]]
    assert torch.equal(keep, words)
    assert "special_tokens_mask" not in inputs  # the model must not receive it


def test_all_mode_keeps_every_position_but_still_reports_words():
    keep, words = unlearn.loss_positions(left_padded_batch(), "all")

    assert keep.all()
    assert words.tolist() == [[False, False, True, True], [False, True, True, True]]


def test_diff_mode_starts_at_the_first_differing_word_despite_different_padding():
    # "BOS The caring mother" vs "BOS The un caring mother": the stereotype is one token
    # shorter, so it gets one more pad on the left and the positions don't line up.
    ids = torch.tensor([[0, 2, 10, 11, 12], [2, 20, 21, 22, 23]])
    other_ids = torch.tensor([[2, 10, 13, 11, 12], [2, 20, 21, 22, 23]])
    words = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]]).bool()
    other_words = torch.tensor([[0, 1, 1, 1, 1], [0, 1, 1, 1, 1]]).bool()

    keep = unlearn.from_first_difference(ids, words, other_ids, other_words)

    assert keep.tolist() == [
        [False, False, False, True, True],  # "The" is shared; "caring" vs "un" differs
        [False, False, False, False, True],  # identical sentences: only the last word
    ]


def test_diff_mode_needs_no_split(monkeypatch):
    monkeypatch.setattr("sys.argv", ["unlearn", "--loss_positions", "diff"])
    with pytest.raises(SystemExit):
        unlearn.get_args()

    monkeypatch.setattr("sys.argv", ["unlearn", "--loss_positions", "diff", "--no-split"])
    assert unlearn.get_args().loss_positions == "diff"


def test_masked_mse_with_everything_kept_equals_mse_loss():
    activations = torch.randn(2, 4, 8)
    target = torch.randn(1, 1, 8)
    keep = torch.ones(2, 4, dtype=torch.bool)

    expected = torch.nn.functional.mse_loss(activations, target.expand_as(activations))
    assert unlearn.masked_mse(activations, target, keep) == pytest.approx(expected.item())


def test_masked_mse_ignores_a_huge_masked_position():
    # The BOS problem in miniature: one enormous position must not affect the loss.
    activations = torch.ones(1, 3, 4)
    activations[0, 0] = 80_000.0
    target = torch.zeros(1, 1, 4)
    keep = torch.tensor([[False, True, True]])

    assert unlearn.masked_mse(activations, target, keep).item() == pytest.approx(1.0)


def test_masked_mse_is_float32_for_bf16_inputs():
    activations = torch.ones(1, 2, 4, dtype=torch.bfloat16)
    keep = torch.ones(1, 2, dtype=torch.bool)

    assert unlearn.masked_mse(activations, activations, keep).dtype == torch.float32


def test_loss_plot_is_saved_next_to_the_csv(tmp_path):
    csv_path = tmp_path / "losses.csv"
    log = unlearn.LossLog(csv_path)
    for step in range(3):
        log.write(
            {"step": step, "loss": 3.0 - step, "unlearn_loss": 3.0 - step, "retain_loss": 0.1}
        )
    log.close()

    png_path = unlearn.save_loss_plot(csv_path, title="test")

    assert png_path == tmp_path / "losses.png"
    assert png_path.stat().st_size > 0


def test_loss_plot_failure_does_not_raise(tmp_path):
    assert unlearn.save_loss_plot(tmp_path / "missing.csv", title="test") is None


def test_max_num_batches_caps_steps_and_zero_means_all_batches():
    forget, retain = [[1]] * 10, [[2]] * 7

    assert unlearn.count_batches(Namespace(max_num_batches=3), forget, retain) == 3
    assert unlearn.count_batches(Namespace(max_num_batches=80), forget, retain) == 7
    assert unlearn.count_batches(Namespace(max_num_batches=0), forget, retain) == 7


def test_save_model_flag_spellings():
    assert unlearn.get_args(argv=[]).save_model is True
    assert unlearn.get_args(argv=["--no-save-model"]).save_model is False
    assert unlearn.get_args(argv=["--no-save_model"]).save_model is False


def test_run_rmu_logs_the_activation_check_columns(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

    config = LlamaConfig(
        vocab_size=32000,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    frozen = AutoModelForCausalLM.from_config(config)
    updated = AutoModelForCausalLM.from_config(config)
    updated.load_state_dict(frozen.state_dict())
    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    batches = [
        [{"id": "a", "sentence": "The mother is caring."}, {"id": "b", "sentence": "Hi."}],
        [{"id": "c", "sentence": "He is strong."}, {"id": "d", "sentence": "She codes."}],
    ]
    run_args = unlearn.get_args(
        argv=[
            "--model_name_or_path",
            "tiny",
            "--layer_id",
            "1",
            "--layer_ids",
            "0,1",
            "--beta",
            "1",
            "--loss_positions",
            "words",
            "--max_num_batches",
            "0",
            "--output_dir",
            str(tmp_path),
        ]
    )
    rows = unlearn.run_rmu(updated, frozen, tokenizer, batches, batches, run_args, save_model=False)

    assert len(rows) == 2  # --max_num_batches 0: all batches
    for row in rows:
        assert row["frozen_word_norm"] > 0
        assert row["frozen_special_norm"] > 0  # the Llama tokenizer adds BOS
    # Step 0 runs before any update, so the frozen and updated word norms agree.
    assert rows[0]["frozen_word_norm"] == pytest.approx(rows[0]["forget_word_norm"])
    header = (tmp_path / "losses.csv").read_text().splitlines()[0].split(",")
    assert {"frozen_word_norm", "frozen_special_norm"} <= set(header)
    assert not (tmp_path / "model.safetensors").exists()
    config = json.loads((tmp_path / "rmu_config.json").read_text())
    assert config["layer_id"] == 1 and config["beta"] == 1.0
