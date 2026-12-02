"""Twin, information rules, history input (no leakage), aspect algorithm, one full date, readout (mock LLM)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twinconv.contract import AnswerDist, Ctx
from twinconv.engine import Belief, DateSession, EngineConfig, PartnerPrior, Side, public_items
from twinconv.history import ASPECTS, RATINGS, SELF, AspectModel, Calib, attach, history_text
from twinconv.itembank import APPRAISAL_ITEMS, BANK, INTERESTS, ITEMS, SETTING, PersonRecord
from twinconv.llm import LLM
from twinconv.readout import arm_scores, aspect_table, round_table
from twinconv.twin import PersonaTwin, gate

INT_ITEMS = [f"int_{k}" for k in INTERESTS]


def person(pid: str, row: int, seed: int) -> PersonRecord:
    rng = np.random.default_rng(seed)
    ans = {it.item_id: int(rng.integers(len(it.options))) for it in ITEMS if it.visibility != "appraisal"}
    ans.pop("int_yoga")                                           # one unobserved item -> twin must predict it
    return PersonRecord(pid, row, 1, seed % 2, ans)


@pytest.fixture
def llm(tmp_path):
    return LLM("mock", cache_path=tmp_path / "c.sqlite")


@pytest.fixture
def people():
    return [person(str(k), k, k) for k in range(12)]


def test_twin_answers(llm, people):
    t = PersonaTwin(people[0], llm)
    ctx = Ctx(SETTING, "0", "1", 0, {"age": 1}, [], "This is your first date tonight.")
    d = t.answer(BANK["int_yoga"], ctx)                           # unobserved -> twin's own answer
    assert isinstance(d, AnswerDist) and np.isclose(d.probs.sum(), 1) and d.source == "predicted"
    obs = t.answer(BANK["int_hiking"], ctx)                       # observed -> the real answer wins
    assert obs.source == "observed" and obs.mode == people[0].answers["int_hiking"]


def test_gate_never_passes_appraisal():
    assert gate({"age": 1, "app_dec": 1, "nonsense": 0}) == {"age": 1}


def test_appraisal_items_are_never_person_values(people):
    for p in people:
        assert not any(k.startswith("app_") for k in p.answers)
    assert all(it.depth == 0 for it in APPRAISAL_ITEMS)


# ---------------------------------------------------------------------------------------------- history
def _night(tmp_path):
    """One wave: person 1 meets 2, 3, 4 in slots 1, 2, 3 of a 4-slot night (midpoint after slot 2)."""
    rows = []
    for o, j in enumerate((2, 3, 4), 1):
        r = {"iid": 1, "pid": j, "order": o, "round": 4, "attr": 2.0 * o, "sinc": 5, "intel": 5, "fun": 5,
             "amb": 5, "shar": 5, "like": o, **{f"{a}1_1": 1.0 for a in ASPECTS}}
        r.update({f"{a}3_1": 6.0 for a in SELF})
        rows.append(r)
    for j in (2, 3, 4):                                             # the partners' own rows (self-ratings)
        r = {"iid": j, "pid": 1, "order": j - 1, "round": 4, **{k: 5.0 for k in RATINGS},
             **{f"{a}1_1": 1.0 for a in ASPECTS}, **{f"{a}3_1": float(j) for a in SELF},
             **{f"{a}3_s": float(j + 3) for a in SELF}}
        rows.append(r)
    p = tmp_path / "night.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    index = {str(k): k - 1 for k in (1, 2, 3, 4)}
    pairs = pd.DataFrame({"wave": 1, "chooser": [0, 0, 0], "chosen": [1, 2, 3], "y": [0, 1, 1], "match": 0})
    return attach(pairs, index, p).set_index("chosen")


def test_history_uses_earlier_dates_only(tmp_path):
    h = _night(tmp_path)
    assert h.loc[1, "h_n"] == 0 and np.isnan(h.loc[1, "h_mean_attr"])           # first date: no history
    assert h.loc[2, "h_n"] == 1 and h.loc[2, "h_mean_attr"] == 2.0             # only slot 1 (attr 2)
    assert h.loc[3, "h_mean_attr"] == 3.0 and h.loc[3, "h_mean_like"] == 1.5   # slots 1-2, never slot 3
    assert "first date" in history_text(h.loc[1]) and "met 2 other people" in history_text(h.loc[3])


def test_partner_self_rating_switches_at_midpoint(tmp_path):
    h = _night(tmp_path)
    assert h.loc[1, "pself_attr"] == 2.0 and h.loc[2, "pself_attr"] == 3.0     # slots 1, 2: pre-event attr3_1
    assert h.loc[3, "pself_attr"] == 7.0 and h.loc[3, "pself_halfway"] == 1    # slot 3 > 4/2: halfway attr3_s
    assert np.allclose(h[[f"w_{a}" for a in ASPECTS]].to_numpy(), 1 / 6)
    assert h["lab_attr"].tolist() == [0.0, 0.0, 1.0]                           # above own mean attr (4)


# ------------------------------------------------------------------------------------------ aspect scores
CAL = Calib(np.full(7, 6.0), np.full(7, 2.0), np.full(5, 7.0), np.ones(5), 0.0, 0.3, np.full(6, 0.3), 0.0, 1.0)


def _model(w, pself=7.0):
    row = {**{f"h_n_{a}": 0 for a in ASPECTS}, **{f"h_mean_{a}": np.nan for a in ASPECTS},
           **{f"h_var_{a}": np.nan for a in ASPECTS}, **{f"w_{a}": v for a, v in zip(ASPECTS, w)},
           **{f"pself_{a}": pself for a in SELF}}
    return AspectModel.build(row, CAL, np.full(len(INT_ITEMS), np.nan), INT_ITEMS)


def test_aspects_follow_affinity_and_weights():
    m = _model(np.full(6, 1 / 6))
    lo, hi = m.scores(0.2), m.scores(0.8)
    assert np.allclose(m.scores(0.5), 6.0)                         # neutral affinity, neutral evidence -> habit
    assert np.allclose(hi - 6.0, 6.0 - lo) and np.all(hi > 6.0)      # equal weights -> every aspect moves equally
    q = (m.scores(0.7) - m.mu) / m.sd
    assert m.w @ q == pytest.approx(np.log(0.7 / 0.3))              # weighted sum equals the standardised affinity
    skew = _model(np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1]))
    d = skew.scores(0.8) - skew.scores(0.5)
    assert d[0] > 3 * d[1] > 0                                      # the aspect the person cares about moves most
    assert _model(np.full(6, 1 / 6), pself=9.0).scores(0.5)[0] > 6.0   # a high self-rating raises that aspect


# ------------------------------------------------------------------------------------------------ one date
@pytest.mark.parametrize("policy", ["penetration", "random", "twin"])
def test_one_date(policy, llm, people):
    prior = PartnerPrior(people[2:])
    cfg = EngineConfig(rounds=6, policy=policy)
    given = {"self_attr": 4, "self_fun": 0}
    A = Side(people[0], PersonaTwin(people[0], llm), 0.4, Belief(prior), given=given,
             history="This is your first date tonight.", aspects_model=_model(np.full(6, 1 / 6)))
    B = Side(people[1], PersonaTwin(people[1], llm), 0.6, Belief(prior))
    res = DateSession(cfg, prior, np.random.default_rng(0)).run(A, B)
    sa, sb = res["sides"]["0"], res["sides"]["1"]
    for s in (sa, sb):
        assert len(s["a_traj"]) == len(s["p_dec"]) == cfg.rounds + 1 and all(0 < a < 1 for a in s["a_traj"])
        assert s["n_learned"] > 0 and np.isfinite(s["belief_err_final"])
    assert sa["a_traj"][0] == 0.4 and sb["a_traj"][0] == 0.6         # anchored at a0
    assert len(sa["aspects"]) == cfg.rounds + 1 and all(len(v) == 6 for v in sa["aspects"]) and sb["aspects"] == []
    assert not any(a["item"] in given and a["speaker"] == "1" and a["kind"] in ("DISCLOSE", "DISCUSS")
                   for a in res["transcript"])                       # given self-ratings are not told again
    for act in res["transcript"]:                                    # only what was observed is "observed"
        if act["source"] == "observed":
            spk = people[0] if act["speaker"] == "0" else people[1]
            assert spk.answers[act["item"]] == act["value"]
    assert set(public_items(people[1])) == {"age", "race", "field"}


def test_readout_tables():
    rng = np.random.default_rng(0)
    n, T = 300, 2
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"wave": rng.integers(1, 4, n), "chooser": rng.integers(0, 40, n), "chosen": rng.integers(40, 80, n),
                       "y": y, "match": 0, "a0": rng.uniform(0.2, 0.8, n), "dec_t0": rng.uniform(0, 1, n)})
    for c in ("h_n", *[f"h_mean_{k}" for k in RATINGS], *[f"pself_{a}" for a in SELF], *[f"w_{a}" for a in ASPECTS]):
        df[c] = rng.normal(size=n)
    for t in range(T + 1):
        df[f"a_t{t}"] = np.clip(0.5 + (0.1 * t) * (y - 0.5) + rng.normal(0, 0.1, n), 0.01, 0.99)
        df[f"dec_t{t}"] = df[f"a_t{t}"]
        for a in ASPECTS:
            df[f"s_{a}_t{t}"] = df[f"a_t{t}"]
    for a in ASPECTS:
        df[f"lab_{a}"] = y.astype(float)
    rt = round_table(df, T, B=50)
    assert rt["AUC"].is_monotonic_increasing and rt.loc[0, "AUC"] < 0.6 < rt.loc[T, "AUC"]
    at = aspect_table(df, T)
    assert list(at["aspect"]) == list(ASPECTS) and at[f"t{T}"].min() > 0.6
    scores, scheme = arm_scores(df, T)
    assert set(scores) == {"A0", "A1", "A2", "A3"} and scheme == "leave-one-wave-out"
    assert np.all((scores["A1"] > 0) & (scores["A1"] < 1))
