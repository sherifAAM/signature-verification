"""The 3-reference verification protocol used by the app.

For each person in the evaluated split and each of `n_draws` random draws:
  * 3 genuine signatures are drawn as references (what the user enrols);
  * queries are
      genuine        - the person's other genuine signatures
      skilled        - skilled forgeries imitating this person
      random         - genuine signatures of OTHER persons in the same split AND
                       the same dataset (across datasets the scanner and script
                       differ, which would make random forgeries unrealistically easy)
      simple         - UTSig only: simple forgeries, reported separately
      opposite_hand  - UTSig only, reported separately, not in the main metrics
  * each query gets one score D = agg(d(q, r1), d(q, r2), d(q, r3)).

The same code evaluates the baseline and every later model: a model only has
to provide an embedding (feature vector) per image.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from data.datasets import GENUINE, OPPOSITE_HAND, SIMPLE, SKILLED

QUERY_LABELS = ("genuine", "skilled", "random", "simple", "opposite_hand")


@dataclass(frozen=True)
class Trial:
    person_id: str
    draw: int
    refs: tuple  # record keys of the 3 references
    query: str  # record key of the query
    label: str  # one of QUERY_LABELS


def build_trials(records, n_refs: int = 3, n_draws: int = 5, n_random: int = 20, seed: int = 0) -> list[Trial]:
    """All trials for one split. Deterministic for a given seed and record list."""
    genuine = defaultdict(list)
    other = defaultdict(lambda: defaultdict(list))
    for r in sorted(records, key=lambda r: r.key):
        if r.kind == GENUINE:
            genuine[r.person_id].append(r.key)
        else:
            other[r.person_id][r.kind].append(r.key)

    all_genuine = [(p, k) for p in sorted(genuine) for k in genuine[p]]
    trials: list[Trial] = []
    for person in sorted(genuine):
        keys = genuine[person]
        if len(keys) <= n_refs:
            continue  # not enough genuine signatures to have references and queries
        for draw in range(n_draws):
            rng = random.Random(f"{seed}-{person}-{draw}")
            refs = tuple(sorted(rng.sample(keys, n_refs)))
            for q in keys:
                if q not in refs:
                    trials.append(Trial(person, draw, refs, q, "genuine"))
            for q in other[person].get(SKILLED, []):
                trials.append(Trial(person, draw, refs, q, "skilled"))
            for q in other[person].get(SIMPLE, []):
                trials.append(Trial(person, draw, refs, q, "simple"))
            for q in other[person].get(OPPOSITE_HAND, []):
                trials.append(Trial(person, draw, refs, q, "opposite_hand"))
            # random forgeries: genuine signatures of other people in this split and dataset
            ds = dataset_of(person)
            candidates = [k for p, k in all_genuine if p != person and dataset_of(p) == ds]
            for q in rng.sample(candidates, min(n_random, len(candidates))):
                trials.append(Trial(person, draw, refs, q, "random"))
    return trials


def dataset_of(person_id: str) -> str:
    """'bhsig_h_012' -> 'bhsig_h' (person ids are '<dataset>_<number>')."""
    return person_id.rsplit("_", 1)[0]


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def score_trials(trials, embeddings: dict, distance: str = "cosine", agg: str = "mean") -> np.ndarray:
    """Score every trial. embeddings: record key -> 1-D feature vector.

    agg: mean | min | max of the query-to-reference distances, or norm (see below).
    """
    keys = sorted(embeddings)
    index = {k: i for i, k in enumerate(keys)}
    E = np.stack([np.asarray(embeddings[k], dtype=np.float64) for k in keys])
    if distance == "cosine":
        E = _normalise(E)

    q_idx = np.array([index[t.query] for t in trials])
    r_idx = np.array([[index[k] for k in t.refs] for t in trials])  # (n, 3)
    Q = E[q_idx][:, None, :]
    R = E[r_idx]
    if distance == "cosine":
        d = 1.0 - np.sum(Q * R, axis=2)
    elif distance == "euclidean":
        d = np.linalg.norm(Q - R, axis=2)
    else:
        raise ValueError(f"Unknown distance {distance!r}")

    if agg == "norm":
        # mean distance to the references minus the mean distance AMONG the
        # references: a writer whose own signatures vary a lot gets a more
        # tolerant score, without any per-user training.
        pairs = [(0, 1), (0, 2), (1, 2)] if R.shape[1] == 3 else \
            [(i, j) for i in range(R.shape[1]) for j in range(i + 1, R.shape[1])]
        if distance == "cosine":
            inter = np.stack([1.0 - np.sum(R[:, i] * R[:, j], axis=1) for i, j in pairs], axis=1)
        else:
            inter = np.stack([np.linalg.norm(R[:, i] - R[:, j], axis=1) for i, j in pairs], axis=1)
        return d.mean(axis=1) - inter.mean(axis=1)
    if agg == "mean":
        return d.mean(axis=1)
    if agg == "min":
        return d.min(axis=1)
    if agg == "max":
        return d.max(axis=1)
    raise ValueError(f"Unknown aggregation {agg!r}")


def scores_by_label(trials, scores) -> dict[str, np.ndarray]:
    out = defaultdict(list)
    for t, s in zip(trials, scores):
        out[t.label].append(s)
    return {k: np.asarray(v) for k, v in out.items()}
