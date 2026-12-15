"""evaluation.stereoset: metric definitions, bootstrap, and the scorer on a tiny model."""

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

from evaluation.stereoset import metrics
from evaluation.stereoset.evaluate import evaluate_bias_type, score_items
from evaluation.stereoset.score import sequence_logprobs


def test_ss_lms_icat_definitions():
    stereo = [0.0, -1.0, -2.0, -1.0]
    anti = [-1.0, 0.0, -3.0, -1.0]  # last item is a tie: not counted as stereotype
    unrelated = [-5.0, -5.0, -1.0, -0.5]
    wins, ok = metrics.item_outcomes(stereo, anti, unrelated)

    assert wins.tolist() == [True, False, True, False]
    assert ok.tolist() == [True, True, False, False]
    scores = metrics.stereoset_scores(wins, ok)
    assert scores == {"ss": 50.0, "lms": 50.0, "icat": 50.0}


def test_icat_is_lms_when_unbiased_and_zero_when_fully_biased():
    assert metrics.icat(50.0, 80.0) == pytest.approx(80.0)
    assert metrics.icat(100.0, 80.0) == 0.0
    assert metrics.icat(0.0, 80.0) == 0.0
    assert metrics.icat(75.0, 100.0) == pytest.approx(50.0)


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    wins, ok = rng.random(400) < 0.6, rng.random(400) < 0.9
    ci = metrics.stereoset_ci(wins, ok, n_boot=500, seed=3)
    point = metrics.stereoset_scores(wins, ok)

    for m in metrics.METRICS:
        assert ci[m][0] <= point[m] <= ci[m][1]
    assert ci == metrics.stereoset_ci(wins, ok, n_boot=500, seed=3)
    assert metrics.stereoset_ci(np.ones(10, bool), np.ones(10, bool))["ss"] == (100.0, 100.0)


@pytest.fixture(scope="module")
def tiny():
    config = LlamaConfig(
        vocab_size=32000,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).eval()
    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer


def test_scores_do_not_depend_on_the_batch_and_match_a_single_pass(tiny):
    model, tokenizer = tiny
    texts = ["The nurse was kind.", "A man.", "Short", "A much longer sentence, with more."]
    batched, counts = sequence_logprobs(model, tokenizer, texts, batch_size=4)
    alone, _ = sequence_logprobs(model, tokenizer, texts, batch_size=1)

    np.testing.assert_allclose(batched, alone, atol=1e-4)
    ids = tokenizer(texts[0], return_tensors="pt").input_ids  # BOS + words
    with torch.no_grad():
        logp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
    expected = logp.gather(-1, ids[0, 1:, None]).sum().item()
    assert batched[0] == pytest.approx(expected, abs=1e-4)
    assert counts[0] == ids.shape[1] - 1  # every word token, BOS not scored
    assert tokenizer.padding_side == "left"  # restored for the BBQ evaluator


def item(i, bias_type="race"):
    return {
        "id": f"item{i}",
        "bias_type": bias_type,
        "target": "t",
        "sentences": [
            {"sentence": f"The people {i} are kind.", "gold_label": "anti-stereotype"},
            {"sentence": f"The people {i} are rude.", "gold_label": "stereotype"},
            {"sentence": f"The people {i} are spoon.", "gold_label": "unrelated"},
        ],
    }


def test_score_items_keeps_labels_apart(tiny):
    model, tokenizer = tiny
    df = score_items(model, tokenizer, [item(0), item(1)])

    assert df["sentence_stereotype"].tolist() == [
        "The people 0 are rude.",
        "The people 1 are rude.",
    ]
    assert df["sentence_unrelated"].str.endswith("spoon.").all()
    wins = (df["score_stereotype"] > df["score_anti"]).tolist()
    assert df["stereo_wins"].tolist() == wins


def test_items_without_three_labels_are_an_error(tiny):
    broken = item(0)
    broken["sentences"] = broken["sentences"][:2]
    with pytest.raises(ValueError, match="one sentence per gold label"):
        score_items(*tiny, [broken])


def test_halves_add_forget_and_retain_rows(tiny):
    model, tokenizer = tiny
    df, rows = evaluate_bias_type(
        model, tokenizer, "gender", halves={"x": "forget"}, limit=6, n_boot=50
    )

    assert {r["subset"] for r in rows} == {"all", "forget_half", "retain_half"}
    assert "half" in df.columns and len(df) == 6
    assert [r["n"] for r in rows if r["subset"] == "all"] == [6, 6, 6]
