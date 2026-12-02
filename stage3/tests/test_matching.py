"""Matching algorithms and their evaluation on small markets; P(match) against Stage 1's m0."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twinmatch.market import STAGE1_CACHE, latest_a0, p_match, wave_r
from twinmatch.match import da_men, da_women, evaluate, hungarian, oracle, random_matching


def market(seed: int, n_m: int = 6, n_w: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    avail = rng.random((n_m, n_w)) < 0.9
    like_mw, like_wm = rng.integers(1, 11, (n_m, n_w)).astype(float), rng.integers(1, 11, (n_m, n_w)).astype(float)
    dec_mw, dec_wm = (like_mw >= 6).astype(float), (like_wm >= 6).astype(float)
    return {"avail": avail, "like_mw": like_mw, "like_wm": like_wm, "dec_mw": dec_mw, "dec_wm": dec_wm,
            "match": (dec_mw * dec_wm).astype(int)}


def one_to_one(pairs) -> bool:
    a, b = zip(*pairs) if pairs else ((), ())
    return len(set(a)) == len(a) and len(set(b)) == len(b)


@pytest.mark.parametrize("seed", range(5))
def test_oracle_deferred_acceptance_is_stable(seed):
    t = market(seed)
    for m, pairs in oracle(t).items():
        assert one_to_one(pairs) and all(t["avail"][a, b] for a, b in pairs)
        if m != "hungarian":
            assert evaluate(pairs, t)["blocking"] == 0                 # stable on the preferences it used
            assert all(t["dec_mw"][a, b] == 1 and t["dec_wm"][a, b] == 1 for a, b in pairs)


@pytest.mark.parametrize("seed", range(5))
def test_deferred_acceptance_stable_on_predictions(seed):
    rng = np.random.default_rng(seed)
    t = market(seed)
    p_mw, p_wm = rng.random(t["avail"].shape), rng.random(t["avail"].shape)
    pred = {**t, "like_mw": p_mw, "like_wm": p_wm, "dec_mw": (p_mw >= 0.5) * 1.0, "dec_wm": (p_wm >= 0.5) * 1.0}
    for f in (da_men, da_women):
        pairs = f(p_mw, p_wm, t["avail"], 0.5)
        assert one_to_one(pairs) and evaluate(pairs, pred)["blocking"] == 0


def test_hungarian_respects_tau_and_availability():
    w = np.array([[0.9, 0.2], [0.8, 0.05]])
    avail = np.array([[True, True], [True, False]])
    assert hungarian(w, avail, 0.0) == [(0, 1), (1, 0)]               # 0.2 + 0.8 > 0.9
    assert hungarian(w, avail, 0.5) == [(0, 0)]                       # 0.2 and 0.05 below tau


def test_evaluate_counts_blocking_pairs():
    t = {"avail": np.ones((2, 2), bool), "like_mw": np.array([[9., 1.], [1., 9.]]),
         "like_wm": np.array([[9., 1.], [1., 9.]]), "dec_mw": np.ones((2, 2)), "dec_wm": np.ones((2, 2)),
         "match": np.eye(2, dtype=int)}
    good, bad = evaluate([(0, 0), (1, 1)], t), evaluate([(0, 1), (1, 0)], t)
    assert good["blocking"] == 0 and good["true_matches"] == 2 and good["rank_sum"] == 4
    assert bad["blocking"] == 2 and bad["in_blocking"] == 4 and bad["true_matches"] == 0


def test_random_matching_is_maximal():
    t = market(1)
    pairs = random_matching(t["avail"], np.random.default_rng(0))
    assert one_to_one(pairs) and len(pairs) == len(hungarian(t["avail"] * 1.0, t["avail"]))


@pytest.mark.skipif(not list(STAGE1_CACHE.glob("crossfit_columbia_*_waves.csv")), reason="no Stage 1 cache")
def test_p_match_reproduces_stage1_m0():
    path = latest_a0()
    c = pd.read_csv(path)
    r = wave_r(path)
    rev = c.set_index(["chooser", "chosen"])["a0"]
    s = c.sample(200, random_state=0)
    a0_ji = rev.reindex(pd.MultiIndex.from_arrays([s["chosen"], s["chooser"]])).to_numpy()
    ok = np.isfinite(a0_ji)
    m = np.array([p_match(x, y, r[w]) for x, y, w in zip(s["a0"][ok], a0_ji[ok], s["wave"][ok])]).ravel()
    assert np.allclose(m, s["m0"][ok], atol=1e-6)
