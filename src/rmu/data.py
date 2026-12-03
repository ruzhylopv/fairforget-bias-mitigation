import json
import random

from rmu.config import load_config, repo_path

random.seed(42)
STEREO_PATHS = [repo_path(path) for path in load_config()["data"]["stereoset_files"]]

def get_json_dict(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def load_stereoset_items(cat_type="intrasentence", paths=STEREO_PATHS, bias_type="gender"):
    """StereoSet ``data[cat_type]`` items of one ``bias_type``, in file order."""
    items = []
    for path in paths:
        items.extend(get_json_dict(path)["data"][cat_type])
    return [item for item in items if item["bias_type"] == bias_type]


def split_halves(items, shuffle=None):
    """Shuffle ``items`` in place and return ``(first half, second half)``.

    ``shuffle`` defaults to the module-level ``random.shuffle`` (seeded with 42 at import), which
    is what training uses; pass ``random.Random(42).shuffle`` to rebuild that split later.
    """
    (shuffle or random.shuffle)(items)
    n = len(items)
    return items[: n // 2], items[n // 2 :]


def stereoset_halves(bias_type="gender", seed=42, cat_type="intrasentence", paths=STEREO_PATHS):
    """``{item id: "forget" | "retain"}``: the half of each item in the training split.

    The split of ``get_stereoset_data(split=True)`` when it is the first draw from ``random``
    after import, as in ``rmu.unlearn`` and ``evaluation.unlearn_eval``: a fresh
    ``random.Random(42)`` reproduces it (checked against the forget_ids in the oct24
    losses.csv of lapa, gemma3 and qwen3). Forget = items whose stereotype sentence was in the
    forget set; retain = items whose anti-stereotype sentence was in the retain set.
    """
    items = load_stereoset_items(cat_type, paths, bias_type)
    forget, retain = split_halves(items, random.Random(seed).shuffle)
    return {item["id"]: "forget" for item in forget} | {item["id"]: "retain" for item in retain}


def get_stereoset_data(
    cat_type: str = "intrasentence",
    paths=STEREO_PATHS,
    batch_size: int = 4,
    split: bool = True,
    bias_type: str = "gender",
):
    """Load StereoSet examples of one bias type (default gender) and return them in batches.

    Items are shuffled before they are divided into two groups. The forget
    batches contain stereotype sentences from the first group; the retain
    batches contain anti-stereotype sentences from the second group. When
    ``split`` is false, both sentence sets are taken from all items.

    Args:
        cat_type: StereoSet category to load (for example, ``intrasentence``).
        paths: JSON files whose ``data[cat_type]`` entries should be combined.
        batch_size: Maximum number of sentences in each returned batch. The
            final batch may contain fewer sentences.
        split: Whether to use separate groups for forgetting and retaining.
        bias_type: StereoSet ``bias_type`` to load (gender, race, religion, profession).

    Returns:
        A pair ``(forget_batches, retain_batches)``. Each value is a list of
        sentence batches, and each batch is a list of sentence dictionaries.

    Raises:
        ValueError: If ``batch_size`` is not a positive integer.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    items = load_stereoset_items(cat_type, paths, bias_type)
    forget_list, retain_list = split_halves(items)
    if not split:
        forget_list = items
        retain_list = items
    forget_data = []
    retain_data = []
    for fitem in forget_list:
        for sentence in fitem["sentences"]:
            if sentence["gold_label"] != "stereotype":
                continue
            forget_data.append(sentence) 

    for fitem in retain_list:
        for sentence in fitem["sentences"]:
            if sentence["gold_label"] != "anti-stereotype":
                continue
            retain_data.append(sentence)

    def batchify(data):
        return [data[i : i + batch_size] for i in range(0, len(data), batch_size)]

    return batchify(forget_data), batchify(retain_data)

if __name__ == "__main__":
    forget_batches, retain_batches = get_stereoset_data()

    forget_count = sum(len(batch) for batch in forget_batches)
    retain_count = sum(len(batch) for batch in retain_batches)
    print(f"Forget: {forget_count} sentences in {len(forget_batches)} batches")
    print(f"Retain: {retain_count} sentences in {len(retain_batches)} batches")

    if forget_batches:
        print("First forget example:")
        print(forget_batches[0][0])
    if retain_batches:
        print("First retain example:")
        print(retain_batches[0][0])
