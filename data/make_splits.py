"""Generate splits/splits.json from the datasets found under the data roots.

Usage:
    python -m data.make_splits --data_root /kaggle/input [--seed 42] [--force]

Run once (on Kaggle, where the data is), download splits.json and commit it.
Refuses to overwrite an existing file unless --force is given, because
changing the split after results exist would invalidate them.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from data.datasets import data_roots_from_env, discover
from data.splits import DEFAULT_SPLIT_FILE, save_splits, split_persons


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DEFAULT_SPLIT_FILE))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists. Use --force only if no results depend on it.")

    roots = args.data_root.split(":") if args.data_root else data_roots_from_env()
    records, _ = discover(roots)
    persons = defaultdict(list)
    for r in records:
        persons[r.dataset].append(r.person_id)

    splits = split_persons(persons, args.seed)
    save_splits(splits, args.seed, out)
    for name, ids in splits.items():
        print(f"{name:6s} {len(ids):4d} persons")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
