"""Person-level train/val/test/cross splits.

Rules (CLAUDE.md, docs/phase1_plan.md):
  * split by PERSON, never by image; no person in more than one split;
  * a forgery belongs to the person it imitates, so it follows that person;
  * CEDAR, BHSig-Hindi and UTSig are split ~70/15/15, each dataset separately;
  * all BHSig-Bengali persons form the held-out 'cross' split.

The split depends only on the sorted person ids and the seed, so it is
reproducible. The file is generated once and committed to splits/.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from data.datasets import BHSIG_BENGALI, BHSIG_HINDI, CEDAR, UTSIG

SPLITS = ("train", "val", "test", "cross")
DEFAULT_SPLIT_FILE = Path(__file__).resolve().parent.parent / "splits" / "splits.json"
SPLIT_DATASETS = (CEDAR, BHSIG_HINDI, UTSIG)
CROSS_DATASETS = (BHSIG_BENGALI,)
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def split_persons(person_ids_by_dataset: dict[str, list[str]], seed: int) -> dict[str, list[str]]:
    """Assign persons to splits. Input: dataset -> person ids."""
    out = {s: [] for s in SPLITS}
    for dataset in sorted(person_ids_by_dataset):
        persons = sorted(set(person_ids_by_dataset[dataset]))
        if dataset in CROSS_DATASETS:
            out["cross"].extend(persons)
            continue
        if dataset not in SPLIT_DATASETS:
            raise ValueError(f"No split rule for dataset {dataset!r}")
        # A separate, seeded RNG per dataset: adding a dataset never changes another's split.
        rng = random.Random(f"{seed}-{dataset}")
        rng.shuffle(persons)
        n = len(persons)
        n_val = round(n * FRACTIONS["val"])
        n_test = round(n * FRACTIONS["test"])
        out["val"].extend(persons[:n_val])
        out["test"].extend(persons[n_val:n_val + n_test])
        out["train"].extend(persons[n_val + n_test:])
    return {s: sorted(v) for s, v in out.items()}


def save_splits(splits: dict[str, list[str]], seed: int, path: Path = DEFAULT_SPLIT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "fractions": FRACTIONS,
        "cross_datasets": list(CROSS_DATASETS),
        "counts": {s: len(v) for s, v in splits.items()},
        "splits": splits,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_splits(path: Path = DEFAULT_SPLIT_FILE) -> dict[str, list[str]]:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m data.make_splits")
    return json.loads(Path(path).read_text())["splits"]


def person_to_split(splits: dict[str, list[str]]) -> dict[str, str]:
    mapping = {}
    for split, persons in splits.items():
        for p in persons:
            if p in mapping:
                raise ValueError(f"Person {p} is in both {mapping[p]} and {split}")
            mapping[p] = split
    return mapping


def records_by_split(records, splits: dict[str, list[str]]):
    """Group records by split. Records of persons not in any split are returned separately."""
    mapping = person_to_split(splits)
    grouped = defaultdict(list)
    missing = []
    for r in records:
        split = mapping.get(r.person_id)
        if split is None:
            missing.append(r)
        else:
            grouped[split].append(r)
    return dict(grouped), missing
