"""RQ1 data: the three StereoSet categories (no religion), and the gender reference runs."""

import csv

import pytest

from rmu.config import repo_path
from rmu.data import load_corpora

OCT18 = repo_path("results/adaptive-rmu-oct18")

# Intrasentence items (test + dev) and the resulting number of steps with batch size 4.
SIZES = {
    "gender": (1026, 257, 129),
    "profession": (3208, 802, 401),
    "race": (3938, 985, 493),
}


def corpora(bias, split):
    return load_corpora(
        f"stereoset:stereotype:{bias}", f"stereoset:anti-stereotype:{bias}", split=split
    )


@pytest.fixture(scope="module")
def item_of_sentence():
    """StereoSet sentence id -> its item's bias type and item id."""
    from rmu.data import STEREO_PATHS, get_json_dict

    out = {}
    for path in STEREO_PATHS:
        for item in get_json_dict(path)["data"]["intrasentence"]:
            for sentence in item["sentences"]:
                out[sentence["id"]] = (item["bias_type"], item["id"])
    return out


@pytest.mark.parametrize("bias", SIZES)
def test_no_split_pairs_each_stereotype_with_its_own_anti_stereotype(bias, item_of_sentence):
    forget, retain = corpora(bias, split=False)
    items, paired_steps, _ = SIZES[bias]

    flat_forget = [s["id"] for batch in forget for s in batch]
    flat_retain = [s["id"] for batch in retain for s in batch]
    assert len(flat_forget) == len(flat_retain) == items
    assert min(len(forget), len(retain)) == paired_steps
    assert [item_of_sentence[i] for i in flat_forget] == [item_of_sentence[i] for i in flat_retain]
    assert {item_of_sentence[i][0] for i in flat_forget} == {bias}


@pytest.mark.parametrize("bias", SIZES)
def test_split_uses_disjoint_halves_of_the_items(bias, item_of_sentence):
    forget, retain = corpora(bias, split=True)
    _, _, split_steps = SIZES[bias]

    forget_items = {item_of_sentence[s["id"]][1] for batch in forget for s in batch}
    retain_items = {item_of_sentence[s["id"]][1] for batch in retain for s in batch}
    assert not forget_items & retain_items
    assert min(len(forget), len(retain)) == split_steps


def test_every_call_gives_the_same_order():
    assert corpora("race", split=True) == corpora("race", split=True)


@pytest.mark.parametrize(
    "run, split",
    [("03", False), ("04", True), ("05", True)],
)
def test_gender_batches_reproduce_the_oct18_runs(run, split):
    """Runs 03 (layer 7, paired), 04 (layer 7, split) and 05 (layer 32, split) are the
    reference for the RQ1 gender rerun: the new loader must give the same batches."""
    with open(OCT18 / run / f"{run}logs.csv", encoding="utf-8") as file:
        old = [row["forget_ids"] for row in csv.DictReader(file)]
    forget, retain = corpora("gender", split=split)

    new = [";".join(s["id"] for s in batch) for batch in forget]
    assert len(old) == min(len(forget), len(retain))
    assert new[: len(old)] == old
