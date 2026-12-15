# Wikitext-2 (raw)

`raw/train.jsonl.gz` and `raw/test.jsonl.gz`: the `train` and `test` splits of
`wikitext-2-raw-v1` from the Hugging Face dataset
[`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext), revision
`b08601e04326c79dfdd32d625aee71d232d685c3`, one JSON object `{"text": ...}` per row in the
original order (train 36,718 rows, test 4,358; empty rows and headings included). Converted from
the parquet files so that the cluster needs neither `datasets` nor `pyarrow`:

```python
import gzip, json, pyarrow.parquet as pq          # uv run --no-project --with pyarrow python
for s in ["train", "test"]:
    rows = pq.read_table(f"wikitext-2-raw-v1/{s}-00000-of-00001.parquet").column("text").to_pylist()
    with gzip.GzipFile(f"{s}.jsonl.gz", "wb", mtime=0) as f:
        for x in rows:
            f.write((json.dumps({"text": x}, ensure_ascii=False) + "\n").encode())
```

Used by RQ3 (`rq3.data.load_wikitext`): train for RAb's retain term, test for drift on neutral
text. Lines of 50 characters or fewer (empty rows, headings) are dropped there.

Licence: CC BY-SA 3.0 and GFDL, as listed on the dataset card.
