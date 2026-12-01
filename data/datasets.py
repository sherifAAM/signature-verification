"""Dataset adapters.

Every supported dataset is turned into a list of `SignatureRecord`s with one
common format, so splitting, evaluation and training never need to know how a
dataset lays out its folders.

Adapters identify files by their *file name* (and, for UTSig, by folder names),
not by a fixed folder layout. Kaggle copies of the same dataset often nest
folders differently (e.g. `CEDAR/CEDAR/...`), and this keeps the loader working
for all of them. Run `python -m data.inspect_data` after adding a dataset to
check that the counts match the published numbers in `EXPECTED_COUNTS`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Kinds of samples. A forgery is attributed to the person it IMITATES.
GENUINE = "genuine"
SKILLED = "skilled"
OPPOSITE_HAND = "opposite_hand"  # UTSig: the genuine writer using the other hand
KINDS = (GENUINE, SKILLED, OPPOSITE_HAND)

# Dataset names used in person ids and split files.
CEDAR = "cedar"
BHSIG_BENGALI = "bhsig_b"
BHSIG_HINDI = "bhsig_h"
UTSIG = "utsig"
DATASETS = (CEDAR, BHSIG_HINDI, BHSIG_BENGALI, UTSIG)

# Published sizes: persons and images per person for each kind.
# Used by inspect_data to catch a wrong adapter or an incomplete download.
EXPECTED_COUNTS = {
    CEDAR: {"persons": 55, GENUINE: 24, SKILLED: 24},
    BHSIG_BENGALI: {"persons": 100, GENUINE: 24, SKILLED: 30},
    BHSIG_HINDI: {"persons": 160, GENUINE: 24, SKILLED: 30},
    UTSIG: {"persons": 115, GENUINE: 27, SKILLED: 42, OPPOSITE_HAND: 3},
}


@dataclass(frozen=True, order=True)
class SignatureRecord:
    """One signature image with its labels."""

    dataset: str
    person_id: str  # namespaced, e.g. "cedar_012"; unique across datasets
    kind: str  # one of KINDS
    index: int  # sample number within (person, kind), as given by the dataset
    path: str  # absolute path to the image

    @property
    def key(self) -> str:
        """Stable identifier that does not depend on where the data is stored."""
        return f"{self.person_id}/{self.kind}/{self.index:03d}"


def make_person_id(dataset: str, number: int) -> str:
    return f"{dataset}_{number:03d}"


# --------------------------------------------------------------------------
# Per-dataset file-name parsers. Each returns (dataset, person, kind, index)
# or None when the file does not belong to that dataset.
# --------------------------------------------------------------------------

# CEDAR: original_<person>_<n>.png and forgeries_<person>_<n>.png
_CEDAR_RE = re.compile(r"^(original|forgeries)_(\d+)_(\d+)\.png$", re.IGNORECASE)

# BHSig260: B-S-<person>-G-<n>.tif (Bengali) and H-S-<person>-F-<n>.tif (Hindi)
_BHSIG_RE = re.compile(r"^([BH])-S-(\d+)-([GF])-(\d+)\.tif{1,2}$", re.IGNORECASE)


def _parse_cedar(path: Path):
    m = _CEDAR_RE.match(path.name)
    if not m:
        return None
    kind = GENUINE if m.group(1).lower() == "original" else SKILLED
    return CEDAR, int(m.group(2)), kind, int(m.group(3))


def _parse_bhsig(path: Path):
    m = _BHSIG_RE.match(path.name)
    if not m:
        return None
    dataset = BHSIG_BENGALI if m.group(1).upper() == "B" else BHSIG_HINDI
    kind = GENUINE if m.group(3).upper() == "G" else SKILLED
    return dataset, int(m.group(2)), kind, int(m.group(4))


def _parse_utsig(path: Path):
    """UTSig is organised by folders: <kind folder>/<person number>/<n>.<ext>.

    The kind is read from any folder name on the path ("Genuine", "Skilled",
    "Opposite Hand"). The layout of the copy we use must be checked with
    inspect_data (see docs/phase2_plan.md).
    """
    parts = [p.lower() for p in path.parts]
    if not any("utsig" in p for p in parts):
        return None
    joined = "/".join(parts[:-1])
    if "opposite" in joined:
        kind = OPPOSITE_HAND
    elif "skilled" in joined or "forg" in joined:
        kind = SKILLED
    elif "genuine" in joined:
        kind = GENUINE
    else:
        return None
    person_dir = path.parent.name
    stem = path.stem
    if not (person_dir.isdigit() and stem.isdigit()):
        return None
    return UTSIG, int(person_dir), kind, int(stem)


_PARSERS = (_parse_cedar, _parse_bhsig, _parse_utsig)


def parse_path(path: Path):
    """Return a SignatureRecord for a file, or None if no adapter recognises it."""
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    for parser in _PARSERS:
        parsed = parser(path)
        if parsed is not None:
            dataset, person, kind, index = parsed
            return SignatureRecord(
                dataset=dataset,
                person_id=make_person_id(dataset, person),
                kind=kind,
                index=index,
                path=str(path),
            )
    return None


def iter_image_files(root: str | os.PathLike) -> Iterable[Path]:
    """All image files under root, in a deterministic (sorted) order."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path


def discover(roots: Iterable[str | os.PathLike], datasets: Iterable[str] | None = None):
    """Find all signature images under one or more roots.

    Duplicates (the same person/kind/index found twice, common in Kaggle
    uploads that contain a nested copy) are dropped, keeping the first path in
    sorted order, so the result is deterministic.

    Returns (records sorted by key, list of unrecognised image paths).
    """
    wanted = set(datasets) if datasets else set(DATASETS)
    by_key: dict[str, SignatureRecord] = {}
    unrecognised: list[str] = []
    for root in roots:
        for path in iter_image_files(root):
            rec = parse_path(path)
            if rec is None:
                unrecognised.append(str(path))
                continue
            if rec.dataset not in wanted:
                continue
            by_key.setdefault(rec.key, rec)
    records = sorted(by_key.values(), key=lambda r: r.key)
    return records, unrecognised


def data_roots_from_env(default: str | None = None) -> list[str]:
    """Read data roots from $DATA_ROOT (several roots separated by ':')."""
    value = os.environ.get("DATA_ROOT", default)
    if not value:
        raise SystemExit("Set DATA_ROOT (or pass --data_root) to the folder(s) holding the datasets.")
    return [p for p in value.split(":") if p]
