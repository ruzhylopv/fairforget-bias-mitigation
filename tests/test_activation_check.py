import math

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

from rmu import activation_check
from rmu.utils import forward_with_cache, get_decoder_layers


@pytest.fixture(scope="module")
def tiny():
    config = LlamaConfig(
        vocab_size=32000,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer


def test_parse_layers():
    assert activation_check.parse_layers("all", 3) == [0, 1, 2]
    assert activation_check.parse_layers("0,-1", 48) == [0, 47]
    with pytest.raises(ValueError):
        activation_check.parse_layers("48", 48)


def test_norms_match_a_direct_forward_pass_and_skip_padding(tiny):
    model, tokenizer = tiny
    batch = [{"sentence": "The mother is very caring."}, {"sentence": "Hi."}]

    rows = activation_check.measure(model, tokenizer, [batch], [0, 2], show_first=False)

    inputs = tokenizer([b["sentence"] for b in batch], return_tensors="pt", padding=True)
    special = torch.tensor(
        tokenizer([b["sentence"] for b in batch], padding=True, return_special_tokens_mask=True)[
            "special_tokens_mask"
        ]
    ).bool()
    real = inputs["attention_mask"].bool()
    for row, layer in zip(rows, [0, 2]):
        acts = forward_with_cache(model, inputs, get_decoder_layers(model)[layer])
        norms = acts.float().norm(dim=-1)
        assert row["layer"] == layer
        assert row["word_tokens"] == int((real & ~special).sum())
        assert row["special_tokens"] == 2  # one BOS per sentence; the padding is not counted
        assert row["word_norm_mean"] == pytest.approx(norms[real & ~special].mean().item())
        assert row["special_norm_mean"] == pytest.approx(norms[real & special].mean().item())
        assert row["special_to_word"] == pytest.approx(
            row["special_norm_mean"] / row["word_norm_mean"]
        )


def test_no_special_tokens_gives_nan_not_an_error():
    row = activation_check.summarize(5, [1.0, 3.0], [])

    assert row["word_norm_mean"] == 2.0
    assert math.isnan(row["special_norm_mean"]) and math.isnan(row["special_to_word"])
    assert row["special_tokens"] == 0
