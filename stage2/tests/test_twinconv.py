"""Twin, information rules, Big Five personality, one full date (mock LLM, no network)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from twinconv.contract import AnswerDist, Ctx
from twinconv.engine import Belief, DateSession, EngineConfig, PartnerPrior, Side, public_items, static_appraisal
from twinconv.itembank import APPRAISAL_ITEMS, BANK, ITEMS, SETTING, PersonRecord
from twinconv.llm import LLM
from twinconv.personality import NONE, Personality, kappa, load_bigfive_proxy, style_weight
from twinconv.twin import PersonaTwin, gate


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


EXTRAVERT = Personality((0.7, 0.8, 0.9, 0.6, -0.5), "test")      # O C E A N


def test_twin_answers(llm, people):
    t = PersonaTwin(people[0], llm)
    ctx = Ctx(SETTING, "0", "1", 0, {"age": 1}, [])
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


def test_personality_neutral_is_population():
    b0 = NONE.vec
    assert kappa(0.25, np.ones(5), 0.5, b0, 3, 4, (0.05, 0.9)) == 0.25
    assert all(style_weight(b0, k, g, pg, 0.5) == 1.0 for k in ("ASK", "DISCLOSE") for g in ("self", "interests")
               for pg in (None, "self"))
    assert NONE.describe() == "" and not NONE.known


def test_personality_directions():
    b = EXTRAVERT.vec
    assert style_weight(b, "DISCLOSE", "interests", None, 0.5) > style_weight(b, "ASK", "interests", None, 0.5)
    assert style_weight(b, "ASK", "self", None, 0.5) > style_weight(b, "ASK", "interests", None, 0.5)   # high O
    beta_p, beta_m = np.array([0, 0, .3, .3, 0]), np.array([0, 0, 0, -.3, .3])
    clip = (0.05, 0.9)
    assert kappa(0.25, beta_p, 0, b, 1, 4, clip) > 0.25           # E, A warm up faster
    assert kappa(0.35, beta_m, 0, b, 1, 4, clip) < 0.35           # A forgives, low N
    assert kappa(0.25, beta_p, 0.5, b, 4, 4, clip) < kappa(0.25, beta_p, 0.5, b, 1, 4, clip)   # high C settles
    assert "outgoing" in EXTRAVERT.describe() and "calm" in EXTRAVERT.describe()


def test_load_bigfive_proxy(tmp_path):
    def rec(iid, run, e, conf=0.5):
        return json.dumps({"iid": iid, "run": run, "status": "success",
                           "result": {"E": {"score": e, "confidence": conf}, "O": {"score": None, "confidence": 0}}})
    f = tmp_path / "bf.jsonl"
    f.write_text("\n".join([rec(1, 1, 0.9), rec(1, 2, 0.7), rec(1, 3, None), rec(2, 1, 0.9), rec(2, 2, None)]))
    out = load_bigfive_proxy(f)
    assert set(out) == {"1"}                                       # iid 2 has only one valid run
    assert np.isclose(out["1"].b[2], (2 * 0.8 - 1) * 0.5) and out["1"].b[0] == 0.0


@pytest.mark.parametrize("pers", [NONE, EXTRAVERT])
@pytest.mark.parametrize("policy", ["penetration", "random", "twin"])
def test_one_date(pers, policy, llm, people):
    prior = PartnerPrior(people[2:])
    cfg = EngineConfig(rounds=3, policy=policy)
    A = Side(people[0], PersonaTwin(people[0], llm, pers), 0.4, Belief(prior))
    B = Side(people[1], PersonaTwin(people[1], llm, pers), 0.6, Belief(prior))
    res = DateSession(cfg, prior, np.random.default_rng(0)).run(A, B)
    for pid, s in res["sides"].items():
        assert len(s["a_traj"]) == cfg.rounds + 1 and all(0 < a < 1 for a in s["a_traj"])
        assert s["a_traj"][0] in (0.4, 0.6)                      # anchored at a0
        assert s["n_learned"] > 0 and np.isfinite(s["belief_err_final"])
        assert len(s["kappa"]) == cfg.rounds and s["bigfive"] == list(pers.b)
        if not pers.known:
            assert set(s["kappa"]) <= {cfg.kappa_plus, cfg.kappa_minus}
    for act in res["transcript"]:                                # only what was observed is "observed"
        if act["source"] == "observed":
            spk = people[0] if act["speaker"] == "0" else people[1]
            assert spk.answers[act["item"]] == act["value"]
    assert set(public_items(people[1])) == {"age", "race", "field"}


def test_static_appraisal(llm, people):
    t = PersonaTwin(people[0], llm)
    s = static_appraisal(t, people[0], people[1], public_items(people[1]))
    assert set(s) == {it.item_id for it in APPRAISAL_ITEMS} and 0 <= s["app_dec"] <= 1
