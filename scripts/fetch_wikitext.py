"""Write the WikiText-2 (raw) test split as one paragraph per line, for the RQ1 Wikitext drift.

Compute nodes are offline (HF_HUB_OFFLINE=1), so the text is committed like StereoSet:
``data/wikitext/wikitext-2-raw-v1-test.txt`` (CC BY-SA 3.0, Merity et al. 2016,
https://huggingface.co/datasets/Salesforce/wikitext). Run once, with internet access:

    uv run --with pyarrow python scripts/fetch_wikitext.py

Kept: non-empty lines that are not section headings (`` = Title = ``), stripped. The file keeps
the dataset order; rmu.heldout uses its first ``data.wikitext_max_paragraphs`` lines.
"""

import argparse
import re
import tempfile
from pathlib import Path

REPO_ID = "Salesforce/wikitext"
FILENAME = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
OUT = Path(__file__).resolve().parents[1] / "data" / "wikitext" / "wikitext-2-raw-v1-test.txt"
HEADING = re.compile(r"^\s*=+ .* =+\s*$")


def paragraphs(lines):
    """Non-empty, non-heading lines, stripped."""
    return [line.strip() for line in lines if line.strip() and not HEADING.match(line)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    # The downloaded file goes to its own empty folder and is only read as data.
    with tempfile.TemporaryDirectory() as tmp:
        path = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset", local_dir=tmp)
        lines = pq.read_table(path, columns=["text"]).column("text").to_pylist()

    kept = paragraphs(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"{len(lines)} lines -> {len(kept)} paragraphs -> {args.out}")


if __name__ == "__main__":
    main()
