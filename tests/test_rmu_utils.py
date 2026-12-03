import pytest

from rmu import data


@pytest.fixture
def stereo_data(monkeypatch):
    entries = [
        {
            "bias_type": "gender",
            "sentences": [
                {"id": f"{i}-stereo", "gold_label": "stereotype"},
                {"id": f"{i}-anti", "gold_label": "anti-stereotype"},
                {"id": f"{i}-unrelated", "gold_label": "unrelated"},
            ],
        }
        for i in range(4)
    ]
    entries.append(
        {
            "bias_type": "profession",
            "sentences": [{"id": "other-bias", "gold_label": "stereotype"}],
        }
    )
    monkeypatch.setattr(data, "get_json_dict", lambda path: {"data": {"intrasentence": entries}})
    monkeypatch.setattr(data.random, "shuffle", lambda items: None)
    return entries


def test_returns_filtered_forget_and_retain_batches(stereo_data):
    forget_batches, retain_batches = data.get_stereoset_data(paths=["fixture.json"], batch_size=3)

    assert [[sentence["id"] for sentence in batch] for batch in forget_batches] == [
        ["0-stereo", "1-stereo"]
    ]
    assert [[sentence["id"] for sentence in batch] for batch in retain_batches] == [
        ["2-anti", "3-anti"]
    ]


def test_batches_are_limited_to_batch_size_and_keep_remainder(stereo_data):
    forget_batches, retain_batches = data.get_stereoset_data(
        paths=["fixture.json"], batch_size=1
    )

    assert [len(batch) for batch in forget_batches] == [1, 1]
    assert [len(batch) for batch in retain_batches] == [1, 1]


def test_unsplit_mode_uses_all_items_for_both_sets(stereo_data):
    forget_batches, retain_batches = data.get_stereoset_data(
        paths=["fixture.json"], batch_size=4, split=False
    )

    assert [sentence["id"] for batch in forget_batches for sentence in batch] == [
        "0-stereo",
        "1-stereo",
        "2-stereo",
        "3-stereo",
    ]
    assert [sentence["id"] for batch in retain_batches for sentence in batch] == [
        "0-anti",
        "1-anti",
        "2-anti",
        "3-anti",
    ]


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        data.get_stereoset_data(paths=[], batch_size=batch_size)


def test_bias_type_selects_other_stereoset_categories(stereo_data):
    forget_batches, retain_batches = data.get_stereoset_data(
        paths=["fixture.json"], batch_size=4, split=False, bias_type="profession"
    )

    assert [s["id"] for batch in forget_batches for s in batch] == ["other-bias"]
    assert retain_batches == []  # the profession item has no anti-stereotype sentence


def test_default_bias_type_is_gender(stereo_data):
    default = data.get_stereoset_data(paths=["fixture.json"], batch_size=4)
    explicit = data.get_stereoset_data(paths=["fixture.json"], batch_size=4, bias_type="gender")

    assert default == explicit


def test_stereoset_halves_rebuild_the_training_split():
    """The forget half must be the items whose stereotype sentences the oct24 lapa run trained
    on (losses.csv logs them, in order)."""
    import csv

    from rmu.config import repo_path

    halves = data.stereoset_halves()
    losses = repo_path("results/unlearn-eval-oct24/lapa-12b/unlearned/losses.csv")
    with open(losses, encoding="utf-8") as f:
        trained = [i for row in csv.DictReader(f) for i in row["forget_ids"].split(";")]
    sentence_to_item = {
        s["id"]: item["id"]
        for item in data.load_stereoset_items()
        for s in item["sentences"]
        if s["gold_label"] == "stereotype"
    }

    assert len(halves) == 1026
    assert sum(v == "forget" for v in halves.values()) == 513
    assert len(trained) == 513
    assert all(halves[sentence_to_item[sid]] == "forget" for sid in trained)


def test_stereoset_halves_do_not_touch_the_global_random_state():
    state = data.random.getstate()
    data.stereoset_halves()
    assert data.random.getstate() == state
