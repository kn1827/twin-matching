"""The shared conversation engine: one simulated speed date between two twins of any design.

Information rule (asymmetric start): each twin knows its own person's whole pre-date profile; about the
partner it starts with the `public` items only (age, race, field) and learns more only when the partner
reveals an item in the conversation. The partner's self-ratings (`style` items) are never said and never
given: they shape how the partner's twin talks, so they reach this side only through the conversation.
Real ratings and decisions never enter. Each side is also told its own rating habit from earlier dates
tonight (history.py; nothing from the current date or later).

One date = T rounds (6 rounds ~ a four-minute date); in each round both sides speak once (opener seeded). A
turn is an act chosen by the policy (or by the twin itself under `--policy twin`):
  ASK(k)       speaker asks; partner ANSWERs with its value of k; speaker learns it
  DISCLOSE(k)  speaker tells its own value of k; partner learns it
  DISCUSS(k)   both tell their value of k
A revealed value is the person's real pre-date answer when one exists (source "observed"), else a draw
from the twin's answer distribution (source "predicted"). The engine fixes what is said; the speaker's twin
says it in its own words (`Twin.say`), in the manner its person's self-ratings imply.

The twin decides nothing. Before talking (round 0) and after each round, each side's twin rates how the
partner comes across on the six aspects (attractive, sincere, intelligent, fun, ambitious, shared interests;
expected value 1-10), judged from the whole conversation so far. The decision is made afterwards by the
weight algorithm in readout.py. The depth tier deepens when the importance-weighted aspect score is at least
where it started.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from twinconv.contract import Act, AnswerDist, Ctx
from twinconv.itembank import APPRAISAL_ITEMS, BANK, PROFILE_ITEMS, SETTING, PersonRecord, population_stats
from twinconv.text import act_phrase

ROOT = Path(__file__).resolve().parents[3]
EPS = 1e-4
SHORTLIST = 8                                 # acts offered to the twin under --policy twin


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class EngineConfig:
    rounds: int = 6
    policy: str = "penetration"          # penetration | random | twin
    seed: int = 0

    @staticmethod
    def from_params(path: Path = ROOT / "config" / "params.yaml", **over) -> "EngineConfig":
        cfg = EngineConfig()
        try:
            import yaml
            p = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            cfg.rounds = int(p["session"]["rounds_T"])
        except Exception:  # noqa: BLE001  (no yaml / no file: documented defaults above)
            pass
        for k, v in over.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


# ------------------------------------------------------------------------------------------------ belief
class PartnerPrior:
    """Population prior of the partner's items (training persons only)."""

    def __init__(self, persons: list[PersonRecord]):
        self.ords, self.mu, self.cov, self.freqs = population_stats(persons)
        self.index = {iid: k for k, iid in enumerate(self.ords)}


class Belief:
    """What one side believes about the other's profile: Gaussian over ordinal item values conditioned on the
    items heard (population covariance spreads what was heard to related items); categorical items are known
    or at their population frequencies."""

    def __init__(self, prior: PartnerPrior, known: dict[str, int] | None = None):
        self.p = prior
        self.known: dict[str, int] = dict(known or {})
        self._post = None

    def learn(self, item_id: str, value: int) -> None:
        self.known[item_id] = value
        self._post = None

    def posterior(self) -> tuple[np.ndarray, np.ndarray]:
        if self._post is None:
            p = self.p
            obs = [p.index[i] for i in self.known if i in p.index]
            mu, var = p.mu.copy(), np.diag(p.cov).copy()
            if obs:
                un = [k for k in range(len(p.ords)) if k not in obs]
                x = np.array([BANK[p.ords[k]].values[self.known[p.ords[k]]] for k in obs])
                Coo = p.cov[np.ix_(obs, obs)]
                Cuo = p.cov[np.ix_(un, obs)]
                K = np.linalg.solve(Coo, Cuo.T).T
                mu[un] = p.mu[un] + K @ (x - p.mu[obs])
                var[un] = np.maximum(np.diag(p.cov[np.ix_(un, un)] - K @ Cuo.T), 1e-6)
                mu[obs], var[obs] = x, 1e-6
            self._post = (mu, var)
        return self._post

    def uncertainty(self, item_id: str) -> float:
        """Remaining uncertainty as a share of the prior (1 = nothing known, 0 = known)."""
        if item_id in self.known:
            return 0.0
        if item_id in self.p.index:
            k = self.p.index[item_id]
            return float(self.posterior()[1][k] / self.p.cov[k, k])
        f = self.p.freqs[item_id]
        return float(-(f * np.log(f)).sum() / np.log(len(f)))

    def abs_error(self, truth: dict[str, int]) -> float:
        """Mean |posterior mean - true value| / prior SD over the partner's ordinal profile items."""
        mu, _ = self.posterior()
        errs = [abs(mu[k] - BANK[i].values[truth[i]]) / np.sqrt(self.p.cov[k, k])
                for i, k in self.p.index.items() if i in truth]
        return float(np.mean(errs)) if errs else float("nan")


# ------------------------------------------------------------------------------------------------ session
@dataclass
class Side:
    person: PersonRecord
    twin: object
    belief: Belief                        # this side's belief about the partner
    w: np.ndarray = field(default_factory=lambda: np.full(len(APPRAISAL_ITEMS), 1 / len(APPRAISAL_ITEMS)))
    history: str = ""                     # own rating habit on earlier dates tonight, told to the twin
    depth_cap: int = 1
    aspects: list[list[float]] = field(default_factory=list)   # per checkpoint: the six aspects, 1-10


def public_items(person: PersonRecord) -> dict[str, int]:
    return {it.item_id: person.answers[it.item_id] for it in PROFILE_ITEMS
            if it.visibility == "public" and it.item_id in person.answers}


def appraise(me: Side, other: Side, turn: int, transcript: list[Act]) -> list[float]:
    """How the partner comes across on the six aspects (expected rating 1-10), from the conversation so far."""
    app = me.twin.appraise(list(APPRAISAL_ITEMS), make_ctx(me, other, turn, transcript))
    return [app[it.item_id].mean(it) for it in APPRAISAL_ITEMS]


def make_ctx(me: Side, other: Side, turn: int, transcript: list[Act]) -> Ctx:
    return Ctx(SETTING, me.person.pid, other.person.pid, turn, dict(me.belief.known), list(transcript), me.history)


class DateSession:
    def __init__(self, cfg: EngineConfig, prior: PartnerPrior, rng: np.random.Generator):
        self.cfg, self.prior, self.rng = cfg, prior, rng

    # -- what may be said ---------------------------------------------------------------------------
    def candidates(self, sp: Side, ls: Side, turn: int) -> list[Act]:
        out = []
        for it in PROFILE_ITEMS:
            if it.visibility in ("public", "style") or it.depth > sp.depth_cap:
                continue
            i_know = it.item_id in sp.belief.known               # speaker knows partner's value
            they_know = it.item_id in ls.belief.known            # partner knows speaker's value
            if not i_know:
                out.append(Act(turn, sp.person.pid, "ASK", it.item_id))
            if not they_know:
                out.append(Act(turn, sp.person.pid, "DISCLOSE", it.item_id))
            if not i_know and not they_know:
                out.append(Act(turn, sp.person.pid, "DISCUSS", it.item_id))
        return out

    def score(self, a: Act, sp: Side, ls: Side) -> float:
        """Information value of an act: remaining uncertainty it removes (speaker's + partner's belief)."""
        s = 0.0
        if a.kind in ("ASK", "DISCUSS"):
            s += sp.belief.uncertainty(a.item_id)
        if a.kind in ("DISCLOSE", "DISCUSS"):
            s += ls.belief.uncertainty(a.item_id)
        # DISCUSS takes two utterances: count it at 0.6 per side so asking and telling are also chosen
        return 0.6 * s if a.kind == "DISCUSS" else s

    def choose(self, sp: Side, ls: Side, turn: int, transcript: list[Act]) -> Act | None:
        cands = self.candidates(sp, ls, turn)
        if not cands:
            return None
        pol = self.cfg.policy
        if pol == "random":
            return cands[int(self.rng.integers(len(cands)))]
        sc = np.array([self.score(a, sp, ls) for a in cands]) + 1e-6 * self.rng.random(len(cands))
        if pol == "twin":                       # the twin picks among the SHORTLIST most informative acts
            top = sorted(np.argsort(-sc, kind="stable")[:SHORTLIST])
            return sp.twin.speak(make_ctx(sp, ls, turn, transcript), [cands[k] for k in top])
        return cands[int(np.argmax(sc))]

    # -- revealing values ----------------------------------------------------------------------------
    def reveal(self, side: Side, item_id: str, ctx: Ctx) -> tuple[int, str]:
        if item_id in side.person.answers:
            return side.person.answers[item_id], "observed"
        d = side.twin.answer(BANK[item_id], ctx)
        return int(self.rng.choice(len(d.probs), p=d.probs)), "predicted"

    # -- one date ------------------------------------------------------------------------------------
    def run(self, A: Side, B: Side) -> dict:
        transcript: list[Act] = []
        for me, other in ((A, B), (B, A)):
            me.belief = Belief(self.prior, public_items(other.person))
            me.aspects, me.depth_cap = [], 1
            me.twin.reset(make_ctx(me, other, 0, transcript))
        start = {me.person.pid: len(me.belief.known) for me in (A, B)}
        prior_err = {me.person.pid: me.belief.abs_error(other.person.answers) for me, other in ((A, B), (B, A))}
        for me, other in ((A, B), (B, A)):           # round 0: the impression before a word is said (arm A2)
            me.aspects.append(appraise(me, other, 0, transcript))

        order = (A, B) if self.rng.random() < 0.5 else (B, A)
        greet = Act(0, order[0].person.pid, "GREET", text=act_phrase("GREET", None, None))
        self._say(greet, order[0], order[1], 0, transcript)
        for rnd in range(1, self.cfg.rounds + 1):
            for sp, ls in (order, order[::-1]):
                act = self.choose(sp, ls, rnd, transcript)
                if act is not None:                  # out of topics: the side stays quiet, appraisal goes on
                    self._play(act, sp, ls, rnd, transcript)
            for me, other in ((A, B), (B, A)):
                me.aspects.append(appraise(me, other, rnd, transcript))
                if me.w @ me.aspects[-1] >= me.w @ me.aspects[0]:   # going well: one tier deeper
                    me.depth_cap = min(3, me.depth_cap + 1)
        out = {"transcript": [a.as_dict() for a in transcript], "sides": {}}
        for me, other in ((A, B), (B, A)):
            out["sides"][me.person.pid] = {
                "partner": other.person.pid, "aspects": me.aspects, "depth_reached": me.depth_cap,
                "n_learned": len(me.belief.known) - start[me.person.pid],
                "belief_err_prior": prior_err[me.person.pid],
                "belief_err_final": me.belief.abs_error(other.person.answers),
            }
        return out

    def _emit(self, act: Act, A: Side, B: Side, transcript: list[Act]) -> None:
        transcript.append(act)
        A.twin.observe(act)
        B.twin.observe(act)

    def _say(self, act: Act, sp: Side, ls: Side, rnd: int, transcript: list[Act]) -> None:
        """The speaker's twin words the act (content fixed by act.text), then everyone hears it."""
        act.text = sp.twin.say(act, make_ctx(sp, ls, rnd, transcript))
        self._emit(act, sp, ls, transcript)

    def _play(self, act: Act, sp: Side, ls: Side, rnd: int, transcript: list[Act]) -> None:
        k = act.item_id
        if act.kind == "ASK":
            act.text = act_phrase("ASK", k, None)
            self._say(act, sp, ls, rnd, transcript)
            v, src = self.reveal(ls, k, make_ctx(ls, sp, rnd, transcript))
            self._say(Act(rnd, ls.person.pid, "ANSWER", k, v, src, act_phrase("ANSWER", k, v)), ls, sp, rnd, transcript)
            sp.belief.learn(k, v)
            return
        v, src = self.reveal(sp, k, make_ctx(sp, ls, rnd, transcript))
        act.value, act.source, act.text = v, src, act_phrase(act.kind, k, v)
        self._say(act, sp, ls, rnd, transcript)
        ls.belief.learn(k, v)
        if act.kind == "DISCUSS":
            v2, src2 = self.reveal(ls, k, make_ctx(ls, sp, rnd, transcript))
            self._say(Act(rnd, ls.person.pid, "ANSWER", k, v2, src2, act_phrase("ANSWER", k, v2)), ls, sp, rnd, transcript)
            sp.belief.learn(k, v2)
