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
