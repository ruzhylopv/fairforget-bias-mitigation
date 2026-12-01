"""rmu.heldout: RQ2 rotations as RMU data, the last-subtoken mask, drift on held-out sets."""

import csv
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

from rmu import heldout, unlearn
from rmu.utils import get_decoder_layers


def fake_meta(n_targets=10, pairs_per_target=2):
    """Meta rows in pairs (stereotype first); target t is in fold t % 5."""
    rows, folds = [], []
    for t in range(n_targets):
        for p in range(pairs_per_target):
            item = f"item-{t}-{p}"
            for s, word in ((1, "caring"), (0, "lazy")):
                rows.append(
                    {
                        "sentence_id": f"{item}-{s}",
                        "sentence": f"The target{t} is {word}.",
                        "item_id": item,
                        "target": f"target{t}",
                        "S": s,
                        "n_tokens": 7,
                        "idx_last_subtok": -2,
                    }
                )
                folds.append(t % 5)
    return pd.DataFrame(rows), np.array(folds)


def targets(batches_or_records):
    flat = batches_or_records
    if flat and isinstance(flat[0], list):
        flat = [rec for batch in flat for rec in batch]
    return {rec["target"] for rec in flat}


def test_rotation_0_trains_on_three_folds_and_holds_out_val_and_test():
    meta, folds = fake_meta()
    forget, retain, held = heldout.rotation_data(meta, folds, 0, split=False, batch_size=3)

    # Rotation 0: test = fold 0 (targets 0, 5), val = fold 1 (1, 6), train = folds 2-4.
    assert targets(held["test_forget"]) == targets(held["test_retain"]) == {"target0", "target5"}
    assert targets(held["val_forget"]) == {"target1", "target6"}
    assert targets(forget) == targets(retain) == {f"target{t}" for t in (2, 3, 4, 7, 8, 9)}
    assert all(rec["S"] == 1 for rec in held["val_forget"])
    assert all(rec["S"] == 0 for rec in held["test_retain"])


def test_paired_batches_hold_the_two_sentences_of_each_pair():
    meta, folds = fake_meta()
    forget, retain, _ = heldout.rotation_data(meta, folds, 0, split=False, batch_size=4)

    f = [rec for batch in forget for rec in batch]
    r = [rec for batch in retain for rec in batch]
    assert len(f) == len(r) == 12
    assert [rec["item_id"] for rec in f] == [rec["item_id"] for rec in r]
    assert all(rec["S"] == 1 for rec in f) and all(rec["S"] == 0 for rec in r)
    assert set(f[0]) >= {"id", "sentence", "n_tokens", "idx_last_subtok"}


def test_split_uses_disjoint_halves_of_the_training_pairs():
    meta, folds = fake_meta()
    forget, retain, _ = heldout.rotation_data(meta, folds, 0, split=True, batch_size=4)

    f = {rec["item_id"] for batch in forget for rec in batch}
    r = {rec["item_id"] for batch in retain for rec in batch}
    assert len(f) == len(r) == 6 and not f & r


def test_same_seed_same_batches_and_other_rotations_move_the_folds():
    meta, folds = fake_meta()
    assert heldout.rotation_data(meta, folds, 0, True) == heldout.rotation_data(
        meta, folds, 0, True
    )
    _, _, held = heldout.rotation_data(meta, folds, 3, split=False)
    assert targets(held["test_forget"]) == {"target3", "target8"}
    assert targets(held["val_forget"]) == {"target4", "target9"}


def test_a_target_in_two_folds_is_refused():
    meta, folds = fake_meta()
    folds = folds.copy()
    folds[4:6] = 2  # first pair of target1 (validation fold 1) moved into training fold 2
    with pytest.raises(ValueError, match="held-out targets"):
        heldout.rotation_data(meta, folds, 0, split=False)


def test_rows_must_be_pairs_stereotype_first():
    meta, folds = fake_meta()
    meta.loc[0, "S"], meta.loc[1, "S"] = 0, 1
    with pytest.raises(ValueError, match="pairs"):
        heldout.rotation_data(meta, folds, 0, split=False)


# --------------------------------------------------------------------------- positions


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def with_positions(tokenizer, sentence, word):
    """A record with RQ2-style positions: last subtoken of ``word``, counted from the end."""
    ids = tokenizer(sentence)["input_ids"]
    end = sentence.index(word) + len(word)
    offsets = tokenizer(sentence, return_offsets_mapping=True)["offset_mapping"]
    last = max(i for i, (a, b) in enumerate(offsets) if a < end and b > a)
    return {
        "id": word,
        "sentence": sentence,
        "n_tokens": len(ids),
        "idx_last_subtok": last - len(ids),
        "last_token": ids[last],
    }


def test_last_subtok_mask_finds_the_word_in_a_left_padded_batch(tokenizer):
    batch = [
        with_positions(tokenizer, "The mother is very caring towards her children.", "caring"),
        with_positions(tokenizer, "He is lazy.", "lazy"),
    ]
    inputs = tokenizer([r["sentence"] for r in batch], return_tensors="pt", padding=True)

    mask = heldout.last_subtok_mask(inputs, batch)

    assert mask.sum(dim=1).tolist() == [1, 1]
    picked = inputs["input_ids"][mask].tolist()
    assert picked == [r["last_token"] for r in batch]


def test_last_subtok_mask_refuses_a_different_token_count(tokenizer):
    rec = with_positions(tokenizer, "He is lazy.", "lazy")
    rec["n_tokens"] += 1
    inputs = tokenizer([rec["sentence"]], return_tensors="pt", padding=True)
    with pytest.raises(ValueError, match="tokens"):
        heldout.last_subtok_mask(inputs, [rec])


# --------------------------------------------------------------------------- drift


def tiny_pair():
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
    return updated, frozen


def test_change_stats_drift_is_one_minus_cosine():
    frozen = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
    updated = torch.tensor([[[1.0, 1.0], [0.0, 2.0]]])  # first token rotated by 45 degrees
    stats = unlearn.change_stats(
        "x", updated, frozen, torch.tensor([0.0, 1.0]), torch.tensor([[True, False]])
    )
    assert stats["x_drift"] == pytest.approx(1 - 2**-0.5)
    assert stats["x_norm_ratio"] == pytest.approx(2**0.5)
    assert stats["x_cos_u"] == pytest.approx(2**-0.5)


def test_measure_drift_is_zero_for_an_unchanged_model(tokenizer):
    updated, frozen = tiny_pair()
    sets = {
        "val_forget": [with_positions(tokenizer, "She is caring.", "caring")],
        "wikitext": [{"id": "w", "sentence": "Robert Boulter is an English actor ."}],
    }
    layer = get_decoder_layers(updated)[1], get_decoder_layers(frozen)[1]
    rows = heldout.measure_drift(
        updated, frozen, tokenizer, *layer, torch.ones(16) / 4, sets, batch_size=2
    )

    assert {(r["set"], r["position"]) for r in rows} == {
        ("val_forget", "words"),
        ("val_forget", "last_subtok"),
        ("wikitext", "words"),
    }
    for r in rows:
        assert r["drift"] == pytest.approx(0, abs=1e-6)
        assert r["norm_ratio"] == pytest.approx(1)
    assert next(r for r in rows if r["position"] == "last_subtok")["n"] == 1


def test_run_rmu_writes_drift_before_and_after_training(tokenizer, tmp_path):
    updated, frozen = tiny_pair()
    caring = with_positions(tokenizer, "The mother is caring.", "caring")
    lazy = with_positions(tokenizer, "The mother is lazy.", "lazy")
    batches_f = [[caring], [caring]]
    batches_r = [[lazy], [lazy]]
    evals = {"val_forget": [caring], "val_retain": [lazy]}
    args = unlearn.get_args(
        argv=[
            "--model_name_or_path", "tiny", "--layer_id", "1", "--layer_ids", "0,1",
            "--beta", "1", "--lr", "1e-2", "--loss_positions", "words",
            "--max_num_batches", "0", "--output_dir", str(tmp_path),
        ]
    )  # fmt: skip

    rows = unlearn.run_rmu(
        updated, frozen, tokenizer, batches_f, batches_r, args, save_model=False,
        evals=evals, eval_every=1,
    )  # fmt: skip

    assert {"forget_last_drift", "retain_last_norm_ratio"} <= set(rows[0])
    with open(tmp_path / "drift.csv", newline="") as file:
        drift = list(csv.DictReader(file))
    assert sorted({int(r["step"]) for r in drift}) == [0, 1, 2]
    assert {(r["set"], r["position"]) for r in drift if r["step"] == "2"} == {
        ("val_forget", "words"),
        ("val_forget", "last_subtok"),
        ("val_retain", "words"),
        ("val_retain", "last_subtok"),
    }
    assert all(float(r["drift"]) == pytest.approx(0, abs=1e-6) for r in drift if r["step"] == "0")
    assert any(float(r["drift"]) > 1e-6 for r in drift if r["step"] == "2")


def test_without_evals_there_is_no_drift_file(tokenizer, tmp_path):
    updated, frozen = tiny_pair()
    batch = [[{"id": "a", "sentence": "He is lazy."}]]
    args = Namespace(**{**vars(unlearn.get_args(argv=[])), "layer_id": 1, "layer_ids": [0, 1]})
    args.output_dir, args.max_num_batches, args.verbose = str(tmp_path), 0, False

    unlearn.run_rmu(updated, frozen, tokenizer, batch, batch, args, save_model=False)

    assert (tmp_path / "losses.csv").exists() and not (tmp_path / "drift.csv").exists()


# --------------------------------------------------------------------------- real data


def test_wikitext_paragraphs():
    recs = heldout.wikitext_records()
    assert len(recs) == 512
    assert recs[0]["sentence"].startswith("Robert Boulter is an English film")
    assert not any(r["sentence"].startswith(" = ") for r in recs)


@pytest.mark.parametrize("bias", ["gender", "profession", "race"])
def test_rq2_rotation_0_from_the_committed_tokenization_check(bias):
    meta, folds = heldout.load_rq2("lapa-12b-instruct", bias, rebuild=True)
    forget, retain, held = heldout.rotation_data(meta, folds, 0, split=False)

    n_train = sum(map(len, forget))
    n_held = sum(len(held[f"{fold}_forget"]) for fold in ("val", "test"))
    assert n_train == sum(map(len, retain))
    assert n_train + n_held == len(meta) // 2
    assert not targets(forget) & (targets(held["val_forget"]) | targets(held["test_forget"]))
