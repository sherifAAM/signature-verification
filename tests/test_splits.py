"""Person-leakage tests (hard constraint in CLAUDE.md)."""

from collections import defaultdict

import pytest

from data.datasets import BHSIG_BENGALI, SKILLED, discover
from data.splits import DEFAULT_SPLIT_FILE, load_splits, person_to_split, records_by_split, split_persons


def _persons(records):
    out = defaultdict(list)
    for r in records:
        out[r.dataset].append(r.person_id)
    return out


def assert_no_leakage(splits):
    seen = {}
    for name, persons in splits.items():
        assert len(persons) == len(set(persons)), f"duplicate person inside {name}"
        for p in persons:
            assert p not in seen, f"{p} is in both {seen[p]} and {name}"
            seen[p] = name


def test_synthetic_split_has_no_person_leakage(fake_root):
    records, _ = discover([fake_root])
    splits = split_persons(_persons(records), seed=42)
    assert_no_leakage(splits)
    grouped, missing = records_by_split(records, splits)
    assert missing == []
    # every image, forgeries included, sits in the split of the person it belongs to / imitates
    mapping = person_to_split(splits)
    for split, recs in grouped.items():
        for r in recs:
            assert mapping[r.person_id] == split
    assert any(r.kind == SKILLED for r in grouped["train"])
    # no image appears twice across splits
    paths = [r.path for recs in grouped.values() for r in recs]
    assert len(paths) == len(set(paths))


def test_bengali_is_only_in_cross(fake_root):
    records, _ = discover([fake_root])
    splits = split_persons(_persons(records), seed=42)
    for name, persons in splits.items():
        has_bengali = any(p.startswith(BHSIG_BENGALI + "_") for p in persons)
        assert has_bengali == (name == "cross")


def test_split_is_reproducible_and_seed_dependent(fake_root):
    records, _ = discover([fake_root])
    p = _persons(records)
    assert split_persons(p, seed=1) == split_persons(p, seed=1)
    big = {"cedar": [f"cedar_{i:03d}" for i in range(55)]}
    assert split_persons(big, 1) != split_persons(big, 2)


def test_split_fractions_on_real_sizes():
    sizes = {"cedar": 55, "bhsig_h": 160, "utsig": 115, "bhsig_b": 100}
    persons = {ds: [f"{ds}_{i:03d}" for i in range(1, n + 1)] for ds, n in sizes.items()}
    s = split_persons(persons, seed=42)
    assert_no_leakage(s)
    assert len(s["cross"]) == 100
    total = 55 + 160 + 115
    assert abs(len(s["train"]) / total - 0.70) < 0.02
    assert sum(len(v) for v in s.values()) == total + 100


@pytest.mark.skipif(not DEFAULT_SPLIT_FILE.exists(), reason="splits/splits.json not generated yet")
def test_committed_split_file_has_no_leakage():
    assert_no_leakage(load_splits())
