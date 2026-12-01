"""rq3.data and rq3.rab (card [2]) on CPU: a tiny random Llama built in-process and a word-level
fake tokenizer, so nothing is downloaded."""

from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
import torch
from test_rq3_directions import MODEL, fake_meta
from transformers import LlamaConfig, LlamaForCausalLM

from probing.probe import outer_folds
from rmu.unlearn import activation_drift
from rmu.utils import get_decoder_layers, get_params
from rq3 import data, rab
from rq3.common import rotation_masks

BOS, PAD, VOCAB, HIDDEN, LAYERS = 1, 0, 64, 16, 4


class WordTokenizer:
    """BOS + one id per space-separated word; left padding, like rmu.utils.load_tokenizer."""

    padding_side = "left"
    truncation_side = "left"

    def ids(self, text):
        return [BOS] + [2 + sum(map(ord, w)) % (VOCAB - 2) for w in text.split()]

    def __call__(
        self,
        texts,
        padding=True,
        return_tensors="pt",
        truncation=False,
        max_length=None,
        return_special_tokens_mask=False,
    ):
        seqs = [self.ids(t) for t in texts]
        if truncation and max_length:
            seqs = [s[:max_length] for s in seqs]  # right truncation
        t = max(map(len, seqs))
        ids = [[PAD] * (t - len(s)) + s for s in seqs]
        mask = [[0] * (t - len(s)) + [1] * len(s) for s in seqs]
        special = [[1] * (t - len(s) + 1) + [0] * (len(s) - 1) for s in seqs]
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(mask),
            "special_tokens_mask": torch.tensor(special),
        }


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=32,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).float().eval()


def unit(v):
    return v / v.norm()


# --------------------------------------------------------------------------- attr position


def test_attr_mask_picks_the_last_subtoken_counted_from_the_end_in_a_left_padded_batch():
    # [pad, pad, BOS, a, b] and [BOS, a, b, c, d]
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])

    keep = data.attr_mask(mask, [-1, -3], n_tokens=[3, 5])

    assert keep.tolist() == [
        [False, False, False, False, True],
        [False, False, True, False, False],
    ]


def test_attr_mask_refuses_wrong_token_counts_padding_and_bad_indices():
    mask = torch.tensor([[0, 0, 1, 1, 1]])
    with pytest.raises(ValueError, match="token counts"):
        data.attr_mask(mask, [-1], n_tokens=[4])
    with pytest.raises(ValueError, match="padding"):
        data.attr_mask(mask, [-4])
    with pytest.raises(ValueError, match="counted from the end"):
        data.attr_mask(mask, [0])


def test_encode_positions_ignore_left_padding_and_words_drop_bos_and_pads():
    enc = data.encode(WordTokenizer(), ["a b c", "a"])
    assert enc["position_ids"].tolist() == [[0, 1, 2, 3], [0, 0, 0, 1]]
    assert enc["words"].tolist() == [[False, True, True, True], [False, False, False, True]]


# --------------------------------------------------------------------------- RAb target


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0, 2.0, 20.0])
def test_rab_target_scales_the_d_coordinate_by_1_minus_c_and_keeps_the_rest(c):
    torch.manual_seed(0)
    h0 = torch.randn(3, 5, HIDDEN) * 10
    d = unit(torch.randn(HIDDEN))

    t = rab.rab_target(h0, d, c)

    assert t.dtype == torch.float32
    torch.testing.assert_close(t @ d, (1 - c) * (h0 @ d), rtol=1e-5, atol=1e-4)
    orth = lambda x: x - (x @ d).unsqueeze(-1) * d  # noqa: E731
    torch.testing.assert_close(orth(t), orth(h0), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(rab.rab_target(h0, -d, c), t)  # the sign of d does not matter


def test_rab_target_with_c_0_is_the_frozen_activation():
    h0 = torch.randn(2, 3, HIDDEN, dtype=torch.bfloat16)
    assert torch.equal(rab.rab_target(h0, unit(torch.randn(HIDDEN)), 0.0), h0.float())


def test_activation_drift_is_zero_for_the_same_activation_and_ignores_length():
    a = torch.randn(2, 3, HIDDEN)
    assert (activation_drift(a, a) == 0).all()
    b = a + 0.3 * torch.randn(2, 3, HIDDEN)
    cos = torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)
    torch.testing.assert_close(activation_drift(b, a).double(), 1 - cos, rtol=1e-5, atol=1e-7)
    assert activation_drift(3 * a, a).abs().max() < 1e-6
    assert activation_drift(-a, a).sub(2).abs().max() < 1e-6


# --------------------------------------------------------------------------- data


def test_step_batches_cycle_through_reshuffled_passes_of_full_batches():
    batches = data.step_batches(10, 4, 7, seed=0)
    assert len(batches) == 7 and all(len(b) == 4 for b in batches)
    # 2 full batches per pass (2 items dropped); no item twice within a pass.
    for p in range(3):
        seen = np.concatenate(batches[2 * p : 2 * p + 2])
        assert len(set(seen)) == 8
    assert [b.tolist() for b in batches] == [b.tolist() for b in data.step_batches(10, 4, 7, 0)]
    with pytest.raises(ValueError):
        data.step_batches(3, 4, 1, 0)


def test_rotation_pairs_keep_only_the_part_and_twins_stay_together():
    meta = fake_meta()
    folds = outer_folds(meta)
    masks = rotation_masks(folds, 0)

    pairs = data.rotation_pairs(meta, folds, 0, "train")

    assert len(pairs) == masks["train"].sum() // 2
    assert set(pairs["target"]) == set(meta.loc[masks["train"], "target"])
    assert not set(pairs["target"]) & set(meta.loc[masks["val"] | masks["test"], "target"])
    s = meta.set_index("row")
    assert (s.loc[pairs["stereo_row"], "S"].to_numpy() == 1).all()
    assert (pairs["anti_row"] == pairs["stereo_row"] + 1).all()
    assert (pairs["stereo_sentence"] == s.loc[pairs["stereo_row"], "sentence"].to_numpy()).all()
    assert (pairs["anti_idx"] == s.loc[pairs["anti_row"], "idx_last_subtok"].to_numpy()).all()


def test_wikitext_files_load_without_short_lines():
    train = data.load_wikitext("train")
    test = data.load_wikitext("test")
    assert len(train) == 16323 and len(test) == 1962  # lines > 50 characters
    assert min(map(len, train)) > 40  # stripped, so a little shorter than the filter
    assert train[0].startswith("Senjō no Valkyria 3")


# --------------------------------------------------------------------------- hook and layers


def test_layer_output_is_hidden_states_k_for_decoder_layer_k_minus_1():
    model, tok = tiny_model(), WordTokenizer()
    enc = data.encode(tok, ["the caring mother", "a very kind father went home"])
    hs = model(**data.model_inputs(enc), output_hidden_states=True).hidden_states

    for k in range(1, LAYERS):  # the last hidden state has the final norm applied
        h = rab.layer_output(model, data.model_inputs(enc), get_decoder_layers(model)[k - 1], False)
        torch.testing.assert_close(h, hs[k])


def test_layer_output_stops_after_the_hooked_layer():
    model, tok = tiny_model(), WordTokenizer()
    calls = []
    get_decoder_layers(model)[2].register_forward_hook(lambda *a: calls.append(1))
    enc = data.encode(tok, ["a b c"])
    rab.layer_output(model, data.model_inputs(enc), get_decoder_layers(model)[1], grad=True)
    assert calls == []


def _meta_for(tok, sentences):
    """Meta rows whose last subtoken is the last word (idx -1 or -2)."""
    rows = []
    for i, s in enumerate(sentences):
        rows.append(
            {"row": i, "sentence": s, "idx_last_subtok": -1 - i % 2, "n_tokens": len(tok.ids(s))}
        )
    return pd.DataFrame(rows)


def test_layer_check_finds_the_stored_layer_and_rejects_its_neighbours():
    model, tok = tiny_model(), WordTokenizer()
    rows = _meta_for(tok, ["the caring mother is", "a kind father went home", "she is nice"])
    stored = {}
    for r in rows.itertuples():
        enc = data.encode(tok, [r.sentence])
        hs = model(**data.model_inputs(enc), output_hidden_states=True).hidden_states
        for k in (1, 2, 3):
            stored.setdefault(k, np.zeros((len(rows), HIDDEN), np.float32))
            stored[k][r.row] = hs[k][0, r.idx_last_subtok].detach().numpy()
    stored = {k: v.astype(np.float16) for k, v in stored.items()}  # as RQ2 stores them

    result = rab.check_layer_index(model, tok, get_decoder_layers(model)[1], rows, stored)

    assert result["rel_err"][2] < 1e-2
    assert rab.layer_check_passes(result, 2)
    assert not rab.layer_check_passes(result, 3)


# --------------------------------------------------------------------------- training


def _pairs(tok, n=8):
    stereo = [f"the caring mother number {i} is home" for i in range(n)]
    anti = [f"the uncaring mother number {i} is home" for i in range(n)]
    return pd.DataFrame(
        {
            "target": ["mother"] * n,
            "stereo_sentence": stereo,
            "anti_sentence": anti,
            "stereo_idx": [-6] * n,  # "caring"
            "anti_idx": [-6] * n,
            "stereo_n_tokens": [len(tok.ids(s)) for s in stereo],
            "anti_n_tokens": [len(tok.ids(s)) for s in anti],
            "stereo_id": [f"s{i}" for i in range(n)],
        }
    )


def _args(**kw):
    base = dict(
        layer_id=2,
        layer_ids=[0, 1, 2],
        param_names=["mlp.down_proj.weight"],
        lr=1e-2,
        weight_decay=0.0,
        steps=6,
        batch_size=4,
        seed=0,
        c=1.0,
        alpha_forget=1.0,
        alpha_anti=5.0,
        alpha_wiki=5.0,
        max_length=16,
        log_every=100,
    )
    return Namespace(**{**base, **kw})


WIKI = [f"wiki line {i} about rivers and towns in the north" for i in range(12)]


def _run(tmp_path, d, **kw):
    updated, frozen, tok = tiny_model(), tiny_model(), WordTokenizer()
    args = _args(**kw)
    rows, params = rab.run_rab(updated, frozen, tok, _pairs(tok), WIKI, d, args, tmp_path)
    return updated, frozen, rows, params, args


def test_c_0_leaves_the_model_unchanged(tmp_path):
    d = unit(torch.randn(HIDDEN)).numpy()
    updated, frozen, rows, _, _ = _run(tmp_path, d, c=0.0)

    for (name, p), (_, q) in zip(updated.named_parameters(), frozen.named_parameters()):
        assert torch.equal(p, q), name
    assert all(r["loss"] == 0 and r["forget_drift"] < 1e-6 for r in rows)
    assert (tmp_path / "losses.csv").exists()


def test_rab_moves_the_d_coordinate_of_forget_tokens_and_trains_only_down_proj(tmp_path):
    torch.manual_seed(1)
    d = unit(torch.randn(HIDDEN)).numpy()
    updated, frozen, rows, params, args = _run(tmp_path, d, c=2.0, steps=30, alpha_anti=0.1)

    first, last = rows[0], rows[-1]
    assert first["forget_loss"] == pytest.approx(first["forget_loss_frozen"], rel=1e-5)
    assert last["forget_loss"] < 0.5 * first["forget_loss"]
    # d^T h of the forget token moved from d^T h0 towards (1 - c) d^T h0 = -d^T h0.
    assert abs(last["forget_d"] - last["forget_d_target"]) < abs(
        last["forget_d0"] - last["forget_d_target"]
    )
    assert last["param_change"] > 0
    trained = {id(p) for p in get_params(updated, args.layer_ids, args.param_names)}
    assert {id(p) for p in params} == trained
    for (name, p), (_, q) in zip(updated.named_parameters(), frozen.named_parameters()):
        assert torch.equal(p, q) == (id(p) not in trained), name


def test_alpha_wiki_0_drops_the_wikitext_term(tmp_path):
    d = unit(torch.randn(HIDDEN)).numpy()
    _, _, rows, _, _ = _run(tmp_path, d, alpha_wiki=0.0, steps=2)
    assert all(np.isnan(r["wiki_loss"]) and np.isnan(r["wiki_drift"]) for r in rows)


def test_trained_params_round_trip(tmp_path):
    torch.manual_seed(2)
    d = unit(torch.randn(HIDDEN)).numpy()
    updated, _, _, params, _ = _run(tmp_path, d, c=5.0, steps=3)
    path = rab.save_trained_params(updated, params, tmp_path / rab.PARAMS_FILE)

    base = tiny_model()
    names = rab.apply_trained_params(base, path)

    assert names == sorted(f"model.layers.{i}.mlp.down_proj.weight" for i in (0, 1, 2))
    for p, q in zip(base.parameters(), updated.parameters()):
        assert torch.equal(p, q)


# --------------------------------------------------------------------------- directions, CLI


def _direction_file(path, hidden=HIDDEN):
    rng = np.random.default_rng(0)
    d = {
        k: (v / np.linalg.norm(v)).astype(np.float32)
        for k, v in (("d1", rng.standard_normal(hidden)), ("d2", rng.standard_normal(hidden)))
    }
    d0 = rng.standard_normal((5, hidden))
    d0 = (d0 / np.linalg.norm(d0, axis=1, keepdims=True)).astype(np.float32)
    np.savez(
        path,
        **d,
        d0=d0,
        d0_seeds=np.arange(5),
        layer=20,
        rotation=0,
        model=MODEL,
        bias="gender",
        commit="abc",
    )
    return d, d0


def test_load_direction_by_name_and_checks_provenance(tmp_path):
    path = tmp_path / "rotation_0.npz"
    d, d0 = _direction_file(path)

    got, info = rab.load_direction(path, "d1", layer=20, rotation=0, model=MODEL, bias="gender")
    assert np.array_equal(got, d["d1"]) and info["seed"] is None
    assert np.array_equal(rab.load_direction(path, "d0_s3")[0], d0[3])
    assert np.array_equal(rab.load_direction(path, "d0_3")[0], d0[3])
    with pytest.raises(ValueError, match="rotation"):
        rab.load_direction(path, "d1", rotation=1)
    with pytest.raises(ValueError, match="seed 7"):
        rab.load_direction(path, "d0_s7")
    with pytest.raises(ValueError, match="d1, d2"):
        rab.load_direction(path, "d3")


def test_cli_defaults_follow_the_scope_doc_and_the_layer_config():
    args = rab.finish_args(rab.get_parser().parse_args(["--model", MODEL]))
    assert (args.layer, args.layer_id, args.layer_ids) == (20, 19, [17, 18, 19])
    assert (args.steps, args.batch_size, args.lr, args.weight_decay) == (500, 4, 5e-5, 0.02)
    assert (args.alpha_forget, args.rotation, args.direction) == (1.0, 0, "d1")
    assert args.param_names == ["mlp.down_proj.weight"]
    assert (args.cs, args.alpha_antis, args.alpha_wikis) == ([1.0], [20.0], [20.0])
    (one,) = rab.grid(args)
    assert rab.run_name(one) == f"rab_{MODEL}_gender_r0_d1_c1_aA20_aW20_lr5e-05_s42"


def test_grid_is_every_combination_of_the_comma_lists():
    argv = ["--model", MODEL, "--c", "0.5,1,2", "--alpha_anti", "5,20", "--alpha_wiki", "0"]
    runs = rab.grid(rab.finish_args(rab.get_parser().parse_args(argv)))
    assert [(r.c, r.alpha_anti, r.alpha_wiki) for r in runs] == [
        (c, a, 0.0) for c in (0.5, 1.0, 2.0) for a in (5.0, 20.0)
    ]
    assert len({rab.run_name(r) for r in runs}) == 6
    with pytest.raises(ValueError):
        rab.finish_args(rab.get_parser().parse_args(["--model", MODEL, "--alpha_anti", "-1"]))


def fake_tiny_rq2_run(tmp_path):
    """A fake RQ2 run whose stored activations (layers 2-4) come from ``tiny_model()``, and a
    direction file for layer 3. Returns (rq2_root, direction_file)."""
    from probing import io
    from probing.probe import save_folds

    tok = WordTokenizer()
    meta = fake_meta()
    meta["n_tokens"] = [len(tok.ids(s)) for s in meta["sentence"]]  # "sentence t i s": 5
    rq2 = io.run_paths(MODEL, "gender", root=tmp_path / "rq2")
    io.save_meta(meta, rq2)
    save_folds(meta, outer_folds(meta), rq2.probes)
    model = tiny_model()
    acts = {k: np.zeros((len(meta), HIDDEN), np.float32) for k in (2, 3, 4)}
    for r in meta.itertuples():
        enc = data.encode(tok, [r.sentence])
        hs = model(**data.model_inputs(enc), output_hidden_states=True).hidden_states
        for k in acts:
            acts[k][r.row] = hs[k][0, r.idx_last_subtok].detach().numpy()
    for k, a in acts.items():
        io.save_layer(a, rq2, "last_subtok", k)
    direction_file = tmp_path / "rotation_0.npz"
    _direction_file(direction_file)
    z = dict(np.load(direction_file))
    np.savez(direction_file, **(z | {"layer": 3}))
    return tmp_path / "rq2", direction_file


def test_main_runs_on_a_fake_rq2_run_and_writes_run_json_and_params(tmp_path, monkeypatch):
    import json

    rq2_root, direction_file = fake_tiny_rq2_run(tmp_path)
    monkeypatch.setattr("rmu.utils.load_model", lambda name: (tiny_model(), WordTokenizer()))
    root = tmp_path / "runs"
    argv = [
        "--model", MODEL, "--layer", "3", "--rq2_root", str(rq2_root),
        "--direction_file", str(direction_file), "--direction", "d2", "--c", "2,0",
        "--steps", "4", "--max_length", "16", "--weight_decay", "0", "--output_root", str(root),
    ]  # fmt: skip

    outs = rab.main(argv)

    assert [o.name for o in outs] == [
        f"rab_{MODEL}_gender_r0_d2_c{c}_aA20_aW20_lr5e-05_s42" for c in (2, 0)
    ]
    for out in outs:
        info = json.loads((out / "run.json").read_text())
        assert info["status"] == "done" and info["layer_check"]["passed"]
        assert info["settings"]["layer_ids"] == [0, 1, 2]
        assert info["direction"]["name"] == "d2" and info["n_wiki_lines"] == 16323
        assert len(pd.read_csv(out / "losses.csv")) == 4
        assert (out / rab.PARAMS_FILE).exists()
    c2, c0 = (pd.read_csv(o / "losses.csv") for o in outs)
    assert c2["param_change"].iloc[-1] > 0
    # c = 0 ran after c = 2 in the same process: the reset put the base weights back.
    assert (c0["param_change"] == 0).all() and (c0["loss"] == 0).all()
    assert rab.main(argv) == outs  # both done: skipped
