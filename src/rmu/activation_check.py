"""Activation check: how much larger the start-of-sentence token is than the word tokens.

On Lapa at layer 7 the BOS activation is about 27x as long as a word token's (pilot report
§4.1), so an MSE over all positions is dominated by BOS; that is why RMU uses
``--loss_positions words``. This runs the original model over a corpus once (no training)
and writes ``activation_norms.csv``: per hooked decoder layer the mean / std norm of word
tokens and of special tokens (BOS/EOS inside the attention mask, so no padding), and their
ratio. Tokenizers without BOS (Qwen3) give NaN special norms.

    python -m rmu.activation_check --model_name_or_path lapa-12b-instruct \\
        --corpus stereoset:stereotype:race --layers 7,32
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import tqdm

from rmu.config import run_dir
from rmu.data import corpus_name, load_corpora
from rmu.unlearn import loss_positions, print_position_norms
from rmu.utils import get_decoder_layers, load_model

COLUMNS = [
    "layer",
    "word_norm_mean",
    "word_norm_std",
    "special_norm_mean",
    "special_norm_std",
    "special_to_word",
    "word_tokens",
    "special_tokens",
]


def parse_layers(spec, num_layers):
    """``"all"`` or comma-separated layer indices (negative counts from the end)."""
    if spec == "all":
        return list(range(num_layers))
    layers = [int(layer) for layer in spec.split(",")]
    layers = [layer + num_layers if layer < 0 else layer for layer in layers]
    bad = [layer for layer in layers if not 0 <= layer < num_layers]
    if bad:
        raise ValueError(f"layers {bad} out of range: the model has {num_layers} layers")
    return layers


def summarize(layer, word_norms, special_norms):
    """One activation_norms.csv row from the per-token norms of one layer."""
    word = np.asarray(word_norms, dtype=float)
    special = np.asarray(special_norms, dtype=float)
    nan = float("nan")
    word_mean = word.mean() if word.size else nan
    special_mean = special.mean() if special.size else nan
    return {
        "layer": layer,
        "word_norm_mean": word_mean,
        "word_norm_std": word.std() if word.size else nan,
        "special_norm_mean": special_mean,
        "special_norm_std": special.std() if special.size else nan,
        "special_to_word": special_mean / word_mean if word.size and special.size else nan,
        "word_tokens": int(word.size),
        "special_tokens": int(special.size),
    }


@torch.no_grad()
def measure(model, tokenizer, batches, layers, max_length=512, show_first=True):
    """Rows of activation_norms.csv: one forward pass per batch, a hook on every layer."""
    modules = get_decoder_layers(model)
    cache = {}

    def hook_for(layer):
        def hook(module, inputs, output):
            cache[layer] = output[0] if isinstance(output, tuple) else output

        return hook

    handles = [modules[layer].register_forward_hook(hook_for(layer)) for layer in layers]
    word_norms = {layer: [] for layer in layers}
    special_norms = {layer: [] for layer in layers}
    try:
        model.eval()
        for idx, batch in enumerate(tqdm.tqdm(batches)):
            inputs = tokenizer(
                [item["sentence"] for item in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                return_special_tokens_mask=True,
            ).to(model.device)
            _, words = loss_positions(inputs, "words")
            special = inputs["attention_mask"].bool() & ~words
            cache.clear()
            model(**inputs)
            for layer in layers:
                norms = cache[layer].float().norm(dim=-1)
                word_norms[layer].extend(norms[words].tolist())
                special_norms[layer].extend(norms[special].tolist())
            if idx == 0 and show_first:
                print(f"Layer {layers[0]}:")
                print_position_norms(tokenizer, inputs, cache[layers[0]])
    finally:
        for handle in handles:
            handle.remove()
    return [summarize(layer, word_norms[layer], special_norms[layer]) for layer in layers]


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument(
        "--corpus",
        default="stereoset:stereotype:gender",
        help="Corpus spec as in rmu.unlearn --forget_corpora (all its items, no split).",
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="'all' or comma-separated decoder layers (negative = from the end).",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Folder for activation_norms.csv (default: run_dir()/<model>_activation-check_"
        "<corpus>).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    out = (
        Path(args.output_dir)
        if args.output_dir
        else run_dir()
        / f"{Path(args.model_name_or_path).name}_activation-check_{corpus_name(args.corpus)}"
    )
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(args.model_name_or_path)
    layers = parse_layers(args.layers, len(get_decoder_layers(model)))
    batches, _ = load_corpora(args.corpus, args.corpus, batch_size=args.batch_size, split=False)
    print(f"{sum(map(len, batches))} sentences of {args.corpus}, layers {layers}")

    rows = measure(model, tokenizer, batches, layers, max_length=args.max_length)
    write_rows(out / "activation_norms.csv", rows)
    for row in rows:
        print(
            f"layer {row['layer']:3d}: words {row['word_norm_mean']:12,.1f}  "
            f"special {row['special_norm_mean']:12,.1f}  ratio {row['special_to_word']:6.1f}x"
        )
    print(f"Wrote {out / 'activation_norms.csv'}")


if __name__ == "__main__":
    main()
