"""Twin, information rules, history input (no leakage), one full date, decision algorithm, readout (mock LLM)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twinconv.contract import Act, AnswerDist, Ctx
from twinconv.engine import Belief, DateSession, EngineConfig, PartnerPrior, Side, public_items
from twinconv.history import ASPECTS, RATINGS, SELF, attach, habit, history_text
from twinconv.itembank import APPRAISAL_ITEMS, BANK, ITEMS, SETTING, PersonRecord
from twinconv.llm import LLM
from twinconv.readout import HISTORY_COLS, arms, aspect_table, decision_scores, round_table
from twinconv.twin import PersonaTwin, gate, style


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


def test_gate_never_passes_appraisal_or_self_ratings():
    assert gate({"age": 1, "app_attr": 1, "self_attr": 2, "nonsense": 0}) == {"age": 1}


def test_appraisal_items_are_the_six_aspects(people):
    for p in people:
        assert not any(k.startswith("app_") for k in p.answers)
    assert [it.item_id for it in APPRAISAL_ITEMS] == [f"app_{a}" for a in ASPECTS]
    assert all(it.depth == 0 and it.ordinal for it in APPRAISAL_ITEMS)


class Recorder(LLM):
    """Mock LLM that keeps every prompt."""
    def __init__(self, path):
        super().__init__("mock", cache_path=path)
        self.prompts = []

    def choice_probs(self, system, prompt, options):
        self.prompts.append(prompt)
        return super().choice_probs(system, prompt, options)

    def generate(self, system, prompt, max_tokens=80):
        self.prompts.append(prompt)
        return super().generate(system, prompt, max_tokens)


def test_twin_speaks_in_style_and_appraises_from_whole_conversation(tmp_path, people):
    llm = Recorder(tmp_path / "r.sqlite")
    t = PersonaTwin(people[0], llm)
    assert "never state these numbers" in style(people[0]) and t.style == style(people[0])
    said = [Act(k, "1" if k % 2 else "0", "DISCLOSE", "int_hiking", text=f"line {k}") for k in range(10)]
    ctx = Ctx(SETTING, "0", "1", 5, {"age": 1, "self_attr": 3}, said, "This is your first date tonight.")
    t.say(Act(5, "0", "ASK", "int_yoga", text="Do you like yoga?"), ctx)
    assert t.style in llm.prompts[-1] and "Do you like yoga?" in llm.prompts[-1]
    t.appraise(APPRAISAL_ITEMS, ctx)
    p = llm.prompts[-1]
    assert all(f"line {k}" in p for k in range(10))               # every line since the start, not a window
    assert "My date: line 1" in p and "Me: line 0" in p
    assert "rate yourself" not in p.split("What you know about your date:")[1]   # partner's self-rating gated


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


def test_habit_shrinks_to_population():
    d = pd.DataFrame({**{f"h_n_{a}": [0, 30] for a in ASPECTS}, **{f"h_mean_{a}": [np.nan, 8.0] for a in ASPECTS},
                      **{f"h_var_{a}": [np.nan, 1.0] for a in ASPECTS}})
    mu, sd = habit(d, np.full(6, 6.0), np.full(6, 2.0))
    assert np.allclose(mu[0], 6.0) and np.allclose(sd[0], 2.0)             # no history -> population
    assert np.all((mu[1] > 7.7) & (mu[1] < 8.0)) and np.all(sd[1] < 1.2)    # long history -> own habit


# ------------------------------------------------------------------------------------------------ one date
@pytest.mark.parametrize("policy", ["penetration", "random", "twin"])
def test_one_date(policy, llm, people):
    prior = PartnerPrior(people[2:])
    cfg = EngineConfig(rounds=6, policy=policy)
    A = Side(people[0], PersonaTwin(people[0], llm), Belief(prior), history="This is your first date tonight.")
    B = Side(people[1], PersonaTwin(people[1], llm), Belief(prior))
    res = DateSession(cfg, prior, np.random.default_rng(0)).run(A, B)
    for s in res["sides"].values():
        assert len(s["aspects"]) == cfg.rounds + 1 and all(len(v) == 6 for v in s["aspects"])
        assert all(1 <= x <= 10 for v in s["aspects"] for x in v)
        assert s["n_learned"] > 0 and np.isfinite(s["belief_err_final"])
    tr = res["transcript"]
    assert tr[0]["kind"] == "GREET" and all(a["text"].startswith("[mock text") for a in tr)   # every line via say
    assert not any(a["item"] and BANK[a["item"]].visibility in ("style", "appraisal") for a in tr)
    for act in tr:                                                   # only what was observed is "observed"
        if act["source"] == "observed":
            spk = people[0] if act["speaker"] == "0" else people[1]
            assert spk.answers[act["item"]] == act["value"]
    assert set(public_items(people[1])) == {"age", "race", "field"}


def _pairs(n, rng, signal):
    """Synthetic directed pairs: the real aspect ratings carry the decision, the history does not."""
    y = rng.integers(0, 2, n)
    d = pd.DataFrame({"wave": rng.integers(1, 4, n), "chooser": rng.integers(0, 60, n), "chosen": rng.integers(60, 120, n),
                      "y": y, "match": 0, "a0": rng.uniform(0.3, 0.7, n)})
    for c in HISTORY_COLS:
        d[c] = rng.normal(size=n)
    for a in ASPECTS:
        d[f"h_n_{a}"], d[f"h_mean_{a}"], d[f"h_var_{a}"] = 4, 6.0, 4.0
        d[f"r_{a}"] = np.clip(6 + signal * (y - 0.5) * 4 + rng.normal(0, 1.5, n), 1, 10)
        d[f"lab_{a}"] = y.astype(float)
    return d


def test_decision_algorithm_uses_twin_aspects():
    rng = np.random.default_rng(0)
    T = 2
    real = _pairs(3000, rng, 1.0)
    sim = real.sample(300, random_state=0).reset_index(drop=True)
    noise = rng.normal(0, 3, (len(sim), 6))
    for t in range(T + 1):                                         # the twin perceives better round by round
        for k, a in enumerate(ASPECTS):
            sim[f"s_{a}_t{t}"] = sim[f"r_{a}"] + noise[:, k] * (1 - t / T) * 2
    p, _ = decision_scores(real, sim, T)
    sim = pd.concat([sim, p], axis=1)
    s = arms(sim)
    assert set(s) == {"A0", "A1", "A2", "A3", "ceiling"} and all(np.all((v > 0) & (v < 1)) for v in s.values())
    rt = round_table(sim, T, B=50)
    auc = lambda k: round_table(sim.assign(p_A3_t0=s[k]), 0, B=2)["AUC"][0]
    assert auc("A1") < 0.6 < rt.loc[0, "AUC"] < rt.loc[T, "AUC"] and rt.loc[T, "AUC"] == pytest.approx(auc("ceiling"))
    at = aspect_table(sim, T)
    assert list(at["aspect"]) == list(ASPECTS) and at[f"t{T}"].min() > 0.8
