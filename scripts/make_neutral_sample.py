"""Draw the neutral-text sample of the redistribution pipeline from WikiText-103 (laptop only).

Fetches the raw test split of Salesforce/wikitext (wikitext-103-raw-v1, 4,358 lines) through
the Hugging Face datasets-server JSON API (no extra dependency), keeps body paragraphs (not
headings, not empty) of --min_words to --max_words words after undoing WikiText's tokenization
(" @-@ " -> "-", " , " -> ", ", ...), and samples --n of them with a fixed seed. Writes::

    data/neutral/wikitext103_test.jsonl       {"id", "row_idx", "n_words", "text"}, row order
    data/neutral/wikitext103_test.meta.json   source, dataset revision, filters, seed, date

Compute nodes have no internet: the sample is committed and redistribution.neutral reads it.
Running it again with the same arguments rewrites the same sample (the API serves the
dataset's current revision; the meta file records which one, and the run stops if it changed
under an existing sample unless --force).

    uv run python scripts/make_neutral_sample.py [--n 300] [--seed 42]
"""

import argparse
import datetime
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request

from rmu.config import repo_path

DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-103-raw-v1"
SPLIT = "test"
API = "https://datasets-server.huggingface.co/rows"
INFO = "https://huggingface.co/api/datasets/" + DATASET
OUT = "data/neutral/wikitext103_test.jsonl"
PAGE = 100  # the API's maximum rows per request
HEADERS = {"User-Agent": "neutral-sample-script"}


def _get_json(url: str, tries: int = 6) -> dict:
    """GET and parse JSON; waits and retries on errors (the API answers 429 when rushed)."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except OSError as error:
            if attempt == tries - 1:
                raise
            retry_after = getattr(error, "headers", None) and error.headers.get("Retry-After")
            wait = int(retry_after) if str(retry_after or "").isdigit() else 10 * (attempt + 1)
            print(f"  {error}; retrying in {wait} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def fetch_rows(log=print) -> list:
    """Every line of the split, in order: [(row_idx, text)]."""
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        query = {"dataset": DATASET, "config": CONFIG, "split": SPLIT}
        query |= {"offset": offset, "length": PAGE}
        page = _get_json(f"{API}?{urllib.parse.urlencode(query)}")
        total = page["num_rows_total"]
        rows += [(r["row_idx"], r["row"]["text"]) for r in page["rows"]]
        offset += PAGE
        time.sleep(0.5)  # be gentle: ~44 requests
    if len(rows) != total or [i for i, _ in rows] != list(range(total)):
        raise SystemExit(f"got {len(rows)} rows of {total}, or out of order; try again")
    log(f"fetched {total} lines of {DATASET}/{CONFIG}/{SPLIT}")
    return rows


def detokenize(text: str) -> str:
    """Undo WikiText's tokenization: "guest @-@ starring" -> "guest-starring", "1 @,@ 000" ->
    "1,000", "Teddy 's" -> "Teddy's", spaces before punctuation and inside brackets/quotes."""
    text = text.strip()
    text = re.sub(r" @(.)@ ", r"\1", text)
    text = re.sub(r" (['’])(s|re|ve|ll|d|m|t)\b", r"\1\2", text)
    text = re.sub(r" n't\b", "n't", text)
    text = re.sub(r" ([.,;:!?%)\]}])", r"\1", text)
    text = re.sub(r"([(\[{$£]) ", r"\1", text)
    text = re.sub(r'" ([^"]*?) "', r'"\1"', text)
    return re.sub(r"\s+", " ", text)


def is_paragraph(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and not stripped.startswith("=")


def sample(rows, n: int, seed: int, min_words: int, max_words: int) -> list:
    """``n`` body paragraphs of min_words..max_words words, drawn with ``seed``, in row order."""
    pool = []
    for row_idx, raw in rows:
        if not is_paragraph(raw):
            continue
        text = detokenize(raw)
        n_words = len(text.split())
        if min_words <= n_words <= max_words:
            pool.append(
                {
                    "id": f"wt103-{SPLIT}-{row_idx}",
                    "row_idx": row_idx,
                    "n_words": n_words,
                    "text": text,
                }
            )
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} paragraphs pass the filters, asked for {n}")
    chosen = random.Random(seed).sample(pool, n)
    return sorted(chosen, key=lambda r: r["row_idx"]), len(pool)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_words", type=int, default=60)
    ap.add_argument("--max_words", type=int, default=250)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--force", action="store_true", help="rewrite even if the revision changed")
    args = ap.parse_args(argv)

    out = repo_path(args.out)
    meta_path = out.with_suffix(".meta.json")
    revision = _get_json(INFO).get("sha")
    if meta_path.exists() and not args.force:
        old = json.loads(meta_path.read_text(encoding="utf-8")).get("revision")
        if old != revision:
            raise SystemExit(
                f"{meta_path} was drawn from revision {old}, the Hub now serves {revision}: the "
                "sample may change. Keep the committed one, or rerun with --force."
            )

    chosen, pool = sample(fetch_rows(), args.n, args.seed, args.min_words, args.max_words)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in chosen:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "source": f"https://huggingface.co/datasets/{DATASET}",
        "config": CONFIG,
        "split": SPLIT,
        "revision": revision,
        "filters": "body paragraphs (no headings, not empty), detokenized, "
        f"{args.min_words}-{args.max_words} words",
        "pool_size": pool,
        "n": args.n,
        "seed": args.seed,
        "sampling": "random.Random(seed).sample(pool, n), then sorted by row_idx",
        "created": datetime.date.today().isoformat(),
        "script": "scripts/make_neutral_sample.py",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    words = sum(r["n_words"] for r in chosen)
    print(f"wrote {out} ({args.n} of {pool} paragraphs, {words} words) and {meta_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
