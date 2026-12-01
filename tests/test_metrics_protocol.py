import numpy as np

from data.datasets import discover
from evaluation.metrics import eer, far_frr, sensitivity_table
from evaluation.protocol import build_trials, score_trials


def test_eer_perfect_and_overlapping():
    e, thr = eer(np.array([0.1, 0.2, 0.3]), np.array([0.6, 0.7, 0.8]))
    assert e == 0.0 and 0.3 <= thr < 0.6
    e, _ = eer(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.25, 0.5, 0.6, 0.7]))
    assert abs(e - 0.25) < 1e-9


def test_far_frr_convention():
    far, frr = far_frr(np.array([0.1, 0.9]), np.array([0.2, 0.8]), threshold=0.5)
    assert far == 0.5 and frr == 0.5  # accept when score <= threshold


def test_sensitivity_table_monotone():
    rng = np.random.default_rng(0)
    gen, imp = rng.normal(0.3, 0.1, 500), rng.normal(0.6, 0.1, 500)
    rows = sensitivity_table(gen, {"skilled": imp})
    thr = [r["threshold"] for r in rows]
    far = [r["far_skilled"] for r in rows]
    assert thr == sorted(thr, reverse=True)  # stricter as FRR target grows
    assert far == sorted(far, reverse=True)


def test_trials_follow_protocol(fake_root):
    records, _ = discover([fake_root])
    recs = [r for r in records if r.dataset == "cedar"]
    trials = build_trials(recs, n_refs=3, n_draws=2, n_random=5, seed=0)
    assert trials == build_trials(recs, n_refs=3, n_draws=2, n_random=5, seed=0)
    person_of = {r.key: r.person_id for r in recs}
    for t in trials:
        assert len(t.refs) == 3 and t.query not in t.refs
        assert all(person_of[k] == t.person_id for k in t.refs)
        if t.label in ("genuine", "skilled"):
            assert person_of[t.query] == t.person_id
        if t.label == "random":
            assert person_of[t.query] != t.person_id
    # 6 persons x 2 draws x (3 genuine queries + 4 skilled + 5 random)
    assert len(trials) == 6 * 2 * (3 + 4 + 5)


def test_scoring_separates_easy_case():
    from evaluation.protocol import Trial

    emb = {"a1": [1, 0], "a2": [1, 0.1], "a3": [1, -0.1], "a4": [1, 0.05], "b1": [0, 1]}
    trials = [Trial("a", 0, ("a1", "a2", "a3"), "a4", "genuine"), Trial("a", 0, ("a1", "a2", "a3"), "b1", "random")]
    for agg in ("mean", "min", "max"):
        s = score_trials(trials, emb, "cosine", agg)
        assert s[0] < s[1]
