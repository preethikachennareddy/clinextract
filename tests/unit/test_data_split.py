import pytest

from src.data.prepare_mtsamples import filter_and_split, mentions_meds_or_vitals


def _rows(n):
    rows = []
    for i in range(n):
        body = f"Note {i}. " + ("Patient takes lisinopril 10 mg daily. BP 120/80. " if i % 3 else "Normal exam. " * 20)
        rows.append({"id": f"mts-{i}", "specialty": "X", "sample_name": "", "text": body * 5})
    rows.append(dict(rows[1], id="dup"))  # exact duplicate under another id
    return rows


def test_filter_dedup_and_strict_split():
    train, test, manifest = filter_and_split(_rows(400), target=250, test_size=120, seed=1)
    assert len(test) == 120 and len(train) == 130
    assert not {r["text_sha256"] for r in train} & {r["text_sha256"] for r in test}
    assert manifest["stats"]["after_dedup"] == 400
    assert all(mentions_meds_or_vitals(r["text"]) for r in train + test)


def test_split_is_deterministic():
    a = filter_and_split(_rows(300), 200, 100, seed=7)[1]
    b = filter_and_split(list(reversed(_rows(300))), 200, 100, seed=7)[1]
    assert [r["text_sha256"] for r in a] == [r["text_sha256"] for r in b]


def test_test_size_bounds():
    with pytest.raises(ValueError):
        filter_and_split(_rows(300), 200, 50, seed=1)
