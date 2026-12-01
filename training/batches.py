"""Training data: P×(K+F) batches, dataset-balanced, with phone-photo augmentation.

A batch holds P writers. For each writer: K genuine signatures and F of the
forgeries that imitate that writer (skilled; for UTSig also simple). With
F=0 (ablation E2) the batch holds K genuine signatures per writer only.

Writers are drawn so that each source dataset gets an equal share of the P
slots, otherwise the 112 Hindi writers would outnumber the 80 UTSig writers,
which are the closest to the Arabic signatures the app targets.

Determinism: the batch plan of epoch e depends only on (seed, e), and every
sample carries its own augmentation seed, so results do not depend on the
number of DataLoader workers and a resumed run sees the same batches.

Opposite-hand samples are never used in training (see docs/phase3_plan.md).
"""

from __future__ import annotations

import random
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import torch
from torch.utils.data import Dataset

from data.augment import augment
from data.datasets import GENUINE, SIMPLE, SKILLED
from data.preprocess import EmptySignatureError, PreprocessConfig, preprocess, read_image

FORGERY_KINDS = (SKILLED, SIMPLE)

# --------------------------------------------------------------------------
# Clean (non-augmented) preprocessed images, computed once and kept in memory
# as uint8 (the preprocessing canvas is uint8, so this is exact).
# --------------------------------------------------------------------------

_PCFG: PreprocessConfig | None = None


def _init_worker(pcfg):
    global _PCFG
    _PCFG = pcfg


def _preprocess_one(path):
    try:
        return np.round(preprocess(read_image(path), _PCFG).image * 255).astype(np.uint8)
    except EmptySignatureError:
        return None


def preprocess_all(paths, pcfg: PreprocessConfig, workers: int = 4, desc: str = ""):
    """List of uint8 (H, W) arrays, None where no ink was found."""
    from tqdm import tqdm

    if workers <= 1:
        _init_worker(pcfg)
        return [_preprocess_one(p) for p in tqdm(paths, desc=desc)]
    with Pool(workers, initializer=_init_worker, initargs=(pcfg,)) as pool:
        return list(tqdm(pool.imap(_preprocess_one, paths, chunksize=16), total=len(paths), desc=desc))


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


class SignatureTrainSet(Dataset):
    """Item = (index, aug_seed) -> (image tensor (1,H,W), writer id, is_forgery).

    With probability p_augment the RAW image is augmented and then preprocessed
    (what a phone photo goes through in the app); otherwise the cached clean
    preprocessing output is used.
    """

    def __init__(self, records, clean_images, writer_ids: dict, pcfg: PreprocessConfig, p_augment: float):
        self.records = records
        self.clean = clean_images
        self.writer_ids = writer_ids
        self.pcfg = pcfg
        self.p_augment = p_augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, item):
        idx, seed = item
        r = self.records[idx]
        rng = np.random.default_rng(seed)
        img = None
        if rng.random() < self.p_augment:
            try:
                img = preprocess(augment(read_image(r.path), rng), self.pcfg).image
            except EmptySignatureError:
                img = None  # augmentation wiped out the ink: use the clean version
        if img is None:
            img = self.clean[idx].astype(np.float32) / 255.0
        return (torch.from_numpy(img)[None],
                self.writer_ids[r.person_id],
                r.kind != GENUINE)


def collate(batch):
    x = torch.stack([b[0] for b in batch])
    writer = torch.tensor([b[1] for b in batch], dtype=torch.long)
    forg = torch.tensor([b[2] for b in batch], dtype=torch.bool)
    return x, writer, forg


# --------------------------------------------------------------------------
# Batch plan
# --------------------------------------------------------------------------


class PKFBatchSampler:
    """Yields lists of (record index, augmentation seed)."""

    def __init__(self, records, P: int, K: int, F: int, steps_per_epoch: int, seed: int,
                 balance_datasets: bool = True):
        self.P, self.K, self.F = P, K, F
        self.steps = steps_per_epoch
        self.seed = seed
        self.balance = balance_datasets
        self.epoch = 0

        self.genuine = defaultdict(list)
        self.forged = defaultdict(list)
        dataset_of = {}
        for i, r in enumerate(records):
            dataset_of[r.person_id] = r.dataset
            if r.kind == GENUINE:
                self.genuine[r.person_id].append(i)
            elif r.kind in FORGERY_KINDS:
                self.forged[r.person_id].append(i)
        # usable writers: at least 2 genuine (anchor + positive), and forgeries if F > 0
        usable = [p for p in sorted(self.genuine)
                  if len(self.genuine[p]) >= 2 and (F == 0 or self.forged[p])]
        self.by_dataset = defaultdict(list)
        for p in usable:
            self.by_dataset[dataset_of[p]].append(p)
        self.writers = usable
        if len(usable) < P:
            raise ValueError(f"Only {len(usable)} usable writers for P={P}")

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.steps

    def _pick_writers(self, rng: random.Random) -> list[str]:
        if not self.balance:
            return rng.sample(self.writers, self.P)
        datasets = sorted(self.by_dataset)
        order = datasets[:]
        rng.shuffle(order)
        # equal share per dataset; the remainder goes to randomly ordered datasets
        quota = {d: self.P // len(datasets) for d in datasets}
        for d in order[: self.P % len(datasets)]:
            quota[d] += 1
        chosen = []
        for d in datasets:
            pool = self.by_dataset[d]
            chosen += rng.sample(pool, min(quota[d], len(pool)))
        rest = [p for p in self.writers if p not in set(chosen)]
        chosen += rng.sample(rest, self.P - len(chosen))  # if a dataset was too small
        return chosen

    @staticmethod
    def _take(rng: random.Random, pool: list[int], n: int) -> list[int]:
        """n items, without replacement when the pool is large enough."""
        if len(pool) >= n:
            return rng.sample(pool, n)
        return pool + [rng.choice(pool) for _ in range(n - len(pool))]

    def __iter__(self):
        rng = random.Random(f"{self.seed}-epoch{self.epoch}")
        for step in range(self.steps):
            batch = []
            for p in self._pick_writers(rng):
                batch += self._take(rng, self.genuine[p], self.K)
                if self.F:
                    batch += self._take(rng, self.forged[p], self.F)
            yield [(i, rng.getrandbits(63)) for i in batch]
