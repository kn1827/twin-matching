"""Processors around any twin, contract conformance, information rules, one full date (mock LLM, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from twinconv.adapter import AdaptedTwin, InputProcessor, OutputProcessor, TwinSpec
from twinconv.contract import Act, AnswerDist, Ctx, check_twin
from twinconv.engine import Belief, DateSession, EngineConfig, PartnerPrior, Side, public_items, static_appraisal
from twinconv.itembank import APPRAISAL_ITEMS, BANK, ITEMS, SETTING, PersonRecord
from twinconv.llm import LLM
from twinconv.twins import REGISTRY, make_twin


def person(pid: str, row: int, seed: int) -> PersonRecord:
    rng = np.random.default_rng(seed)
    ans = {it.item_id: int(rng.integers(len(it.options))) for it in ITEMS if it.visibility != "appraisal"}
    ans.pop("int_yoga")                                           # one unobserved item -> twin must predict it
    return PersonRecord(pid, row, 1, seed % 2, ans)


class ScoreTwin:
    """A foreign twin with its own format: reads a JSON-like record, answers {"score": x} on a 1-5 scale,
    picks turns by option text. Never imports the framework's types."""
    SPEC = TwinSpec("score", frozenset({"L0", "L2"}), input_format="record", output_format="json", scale=(1, 5))

    def __init__(self, profile: dict, llm=None, **_):
        self.profile, self.seen = profile, []

    def answer(self, record: dict, options: list[str]):
        self.seen.append(record)
        return {"score": 4} if "app_dec" != record["item_id"] else "yes"

    def speak(self, record: dict, options: list[str]):
        return {"choice": options[-1], "text": "hi"}


@pytest.fixture
def llm(tmp_path):
    return LLM("mock", cache_path=tmp_path / "c.sqlite")


@pytest.fixture
def people():
    return [person(str(k), k, k) for k in range(12)]


def build(design, p, llm):
    if design == "score":
        return AdaptedTwin(ScoreTwin(InputProcessor(ScoreTwin.SPEC).profile(p)), ScoreTwin.SPEC, p)
    return make_twin(design, p, llm)


DESIGNS = sorted(REGISTRY) + ["score"]


@pytest.mark.parametrize("design", DESIGNS)
def test_contract(design, llm, people):
    t = build(design, people[0], llm)
    assert check_twin(t) == []
    ctx = Ctx(SETTING, "0", "1", 0, {"age": 1}, [])
    t.reset(ctx)
    d = t.answer(BANK["int_yoga"], ctx)                           # unobserved -> twin's own answer
    assert isinstance(d, AnswerDist) and np.isclose(d.probs.sum(), 1) and len(d.probs) == len(BANK["int_yoga"].options)
    obs = t.answer(BANK["int_hiking"], ctx)                       # observed -> the real answer wins
    assert obs.source == "observed" and obs.mode == people[0].answers["int_hiking"]


def test_output_processor_formats():
    spec = TwinSpec("x", frozenset({"L0"}), output_format="json", scale=(1, 5))
    out, it, dec = OutputProcessor(spec), BANK["int_hiking"], BANK["app_dec"]
    assert out.dist([1, 1, 2, 0, 0], it).probs[2] == 0.5                    # probability vector
    assert out.dist("B", it).mode == 1 and out.dist(" c. ", it).mode == 2   # letters
    assert out.dist({"score": 5}, it).mode == 4 and out.dist("1", it).mode == 0   # native 1-5 scale -> 5 bins
    assert out.dist('{"p": [0, 1]}', dec).mode == 1 and out.dist("Yes", dec).mode == 1   # JSON text, option text
    bad = out.dist("no idea", it)
    assert np.allclose(bad.probs, 0.2) and out.flags["unparsed"] == 1      # unparsed -> uniform + flag
    assert out.dist([1, 2], it).probs.std() == 0 and out.flags["bad_vector"] == 1


def test_input_gate_never_passes_appraisal(people):
    inp = InputProcessor(ScoreTwin.SPEC)
    ctx = Ctx(SETTING, "0", "1", 0, {"age": 1, "app_dec": 1, "nonsense": 0}, [])
    rec, opts = inp.question(BANK["app_like"], ctx)
    assert rec["partner"] == {"age": BANK["age"].options[1]} and opts == list(BANK["app_like"].options)
    assert set(inp.profile(people[0])["answers"]) == set(people[0].answers)


def test_appraisal_items_are_never_person_values(people):
    for p in people:
        assert not any(k.startswith("app_") for k in p.answers)
    assert all(it.depth == 0 for it in APPRAISAL_ITEMS)


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("policy", ["penetration", "random", "twin"])
def test_one_date(design, policy, llm, people):
    prior = PartnerPrior(people[2:])
    cfg = EngineConfig(rounds=3, policy=policy)
    A = Side(people[0], build(design, people[0], llm), 0.4, Belief(prior))
    B = Side(people[1], build(design, people[1], llm), 0.6, Belief(prior))
    res = DateSession(cfg, prior, np.random.default_rng(0)).run(A, B)
    for pid, s in res["sides"].items():
        assert len(s["a_traj"]) == cfg.rounds + 1 and all(0 < a < 1 for a in s["a_traj"])
        assert s["a_traj"][0] in (0.4, 0.6)                      # anchored at a0
        assert s["n_learned"] > 0
        assert np.isfinite(s["belief_err_final"])
    for act in res["transcript"]:                                # only what was observed is "observed"
        if act["source"] == "observed":
            spk = people[0] if act["speaker"] == "0" else people[1]
            assert spk.answers[act["item"]] == act["value"]
    assert set(public_items(people[1])) == {"age", "race", "field"}
    if design == "score":
        assert A.twin.out.flags == {} and all("partner" in r for r in A.twin.native.seen)


def test_static_appraisal(llm, people):
    t = make_twin("persona", people[0], llm)
    s = static_appraisal(t, people[0], people[1], public_items(people[1]))
    assert set(s) == {it.item_id for it in APPRAISAL_ITEMS} and 0 <= s["app_dec"] <= 1
