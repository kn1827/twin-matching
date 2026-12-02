"""The shared conversation engine: one simulated speed date between two twins of any design.

Information rule (asymmetric start): each twin knows its own person's whole pre-date profile; about the
partner it starts with the `public` items only (age, race, field) and learns more only when the partner
reveals an item in the conversation. Appraisal items are the twin's own judgements; real ratings and
decisions never enter.

One date = T rounds; in each round both sides speak once (opener seeded). A turn is an act chosen by the
policy (or by the twin itself under `--policy twin`):
  ASK(k)       speaker asks; partner ANSWERs with its value of k; speaker learns it
  DISCLOSE(k)  speaker tells its own value of k; partner learns it
  DISCUSS(k)   both tell their value of k
A revealed value is the person's real pre-date answer when one exists (source "observed"), else a draw
from the twin's answer distribution (source "predicted"). After each round both sides appraise the partner
and update affinity, anchored at Stage 1's a0:
  l_t = l_{t-1} + kappa_t * (logit P_t(dec) - l_{t-1}),
  kappa_t = kappa^{+-} * exp(beta^{+-} . b - beta_delta * b_C * t / T)   (+ when rising, - when falling)
with kappa_plus < kappa_minus (negativity bias) and the Big Five weights from config/params.yaml. b is the
side's centred Big Five (personality.py); b = 0 (unknown) gives the population kappa. The same b tilts the
penetration policy (style_weight): who tells vs asks, abstract vs concrete topics, following the partner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from twinconv.contract import Act, AnswerDist, Ctx
from twinconv.itembank import (APPRAISAL_ITEMS, APPRAISAL_QUICK, BANK, PROFILE_ITEMS, SETTING, PersonRecord,
                               population_stats)
from twinconv.personality import NONE, kappa, style_weight
from twinconv.text import act_phrase

ROOT = Path(__file__).resolve().parents[3]
EPS = 1e-4
SHORTLIST = 8                                 # acts offered to the twin under --policy twin


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


@dataclass
class EngineConfig:
    rounds: int = 4
    policy: str = "penetration"          # penetration | random | twin
    kappa_plus: float = 0.25
    kappa_minus: float = 0.35
    eps_a: float = 0.01
    kappa_clip: tuple[float, float] = (0.05, 0.9)
    beta_plus: tuple[float, ...] = (0.0, 0.0, 0.3, 0.3, 0.0)     # O C E A N
    beta_minus: tuple[float, ...] = (0.0, 0.0, 0.0, -0.3, 0.3)
    beta_delta: float = 0.5
    style_gamma: float = 0.5
    appraise_every_round: bool = True    # quick appraisal (like, dec) after each round; full set at the end
    seed: int = 0

    @staticmethod
    def from_params(path: Path = ROOT / "config" / "params.yaml", **over) -> "EngineConfig":
        cfg = EngineConfig()
        try:
            import yaml
            p = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            cfg.rounds = int(p["session"]["rounds_T"])
            a = p["affinity"]
            cfg.kappa_plus, cfg.kappa_minus, cfg.eps_a = float(a["kappa_plus"]), float(a["kappa_minus"]), float(a["eps_a"])
            cfg.kappa_clip = tuple(float(x) for x in a["kappa_clip"])
            b = p["personality"]
            cfg.beta_plus = tuple(float(b["beta_plus"][t]) for t in "OCEAN")
            cfg.beta_minus = tuple(float(b["beta_minus"][t]) for t in "OCEAN")
            cfg.beta_delta, cfg.style_gamma = float(b["beta_delta"]), float(b["style_gamma"])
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
    a0: float
    belief: Belief                        # this side's belief about the partner
    ell: float = 0.0
    traj: list[float] = field(default_factory=list)
    p_dec: list[float] = field(default_factory=list)
    like: list[float] = field(default_factory=list)
    depth_cap: int = 1
    final: dict | None = None
    kappas: list[float] = field(default_factory=list)

    @property
    def b(self) -> np.ndarray:
        return getattr(self.twin, "personality", NONE).vec


def public_items(person: PersonRecord) -> dict[str, int]:
    return {it.item_id: person.answers[it.item_id] for it in PROFILE_ITEMS
            if it.visibility == "public" and it.item_id in person.answers}


def all_disclosable(person: PersonRecord) -> dict[str, int]:
    return {it.item_id: person.answers[it.item_id] for it in PROFILE_ITEMS
            if it.visibility in ("public", "disclosable") and it.item_id in person.answers}


def appraise(twin, ctx: Ctx, items) -> dict[str, AnswerDist]:
    return twin.appraise(list(items), ctx)


def summarize(app: dict[str, AnswerDist]) -> dict[str, float]:
    out = {}
    for iid, d in app.items():
        it = BANK[iid]
        out[iid] = float(d.probs[1]) if iid == "app_dec" else d.mean(it)
    return out


def make_ctx(me: Side, other: Side, turn: int, transcript: list[Act]) -> Ctx:
    return Ctx(SETTING, me.person.pid, other.person.pid, turn, dict(me.belief.known), list(transcript))


def static_appraisal(twin, me: PersonRecord, other: PersonRecord, known: dict[str, int]) -> dict[str, float]:
    """A2-type arm: the twin judges the partner once, with `known` items and no conversation."""
    ctx = Ctx(SETTING, me.pid, other.pid, 0, dict(known), [])
    twin.reset(ctx)
    return summarize(appraise(twin, ctx, APPRAISAL_ITEMS))


class DateSession:
    def __init__(self, cfg: EngineConfig, prior: PartnerPrior, rng: np.random.Generator):
        self.cfg, self.prior, self.rng = cfg, prior, rng

    # -- what may be said ---------------------------------------------------------------------------
    def candidates(self, sp: Side, ls: Side, turn: int) -> list[Act]:
        out = []
        for it in PROFILE_ITEMS:
            if it.visibility == "public" or it.depth > sp.depth_cap:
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
        last = next((a.item_id for a in reversed(transcript) if a.speaker == ls.person.pid and a.item_id), None)
        pg = BANK[last].group if last else None
        b = sp.b
        sc = np.array([self.score(a, sp, ls) * style_weight(b, a.kind, BANK[a.item_id].group, pg, self.cfg.style_gamma)
                       for a in cands]) + 1e-6 * self.rng.random(len(cands))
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
        cfg = self.cfg
        transcript: list[Act] = []
        for me, other in ((A, B), (B, A)):
            me.belief = Belief(self.prior, public_items(other.person))
            me.ell = float(logit(me.a0))
            me.traj = [me.a0]
            me.p_dec, me.like, me.final, me.depth_cap, me.kappas = [], [], None, 1, []
            me.twin.reset(make_ctx(me, other, 0, transcript))
        # turn-0 appraisal = the twin seeing only the public items (arm A2a)
        a2a = {}
        for me, other in ((A, B), (B, A)):
            app = summarize(appraise(me.twin, make_ctx(me, other, 0, transcript), APPRAISAL_ITEMS))
            a2a[me.person.pid] = app
            me.p_dec, me.like = [app["app_dec"]], [app["app_like"]]
        prior_err = {me.person.pid: me.belief.abs_error(other.person.answers) for me, other in ((A, B), (B, A))}

        order = (A, B) if self.rng.random() < 0.5 else (B, A)
        greet = Act(0, order[0].person.pid, "GREET", text=act_phrase("GREET", None, None))
        self._emit(greet, A, B, transcript)
        ended = False
        for rnd in range(1, cfg.rounds + 1):
            for sp, ls in (order, order[::-1]):
                act = self.choose(sp, ls, rnd, transcript)
                if act is None:
                    ended = True
                    continue
                self._play(act, sp, ls, rnd, transcript)
            items = APPRAISAL_ITEMS if rnd == cfg.rounds else (APPRAISAL_QUICK if cfg.appraise_every_round else [])
            for me, other in ((A, B), (B, A)):
                if items:
                    app = summarize(appraise(me.twin, make_ctx(me, other, rnd, transcript), items))
                    me.p_dec.append(app["app_dec"])
                    me.like.append(app["app_like"])
                    if rnd == cfg.rounds:
                        me.final = app
                    self._update(me, rnd)
                    if me.traj[-1] >= me.traj[0]:              # things going well: go one tier deeper
                        me.depth_cap = min(3, me.depth_cap + 1)
            if ended:
                break
        for me, other in ((A, B), (B, A)):                          # ran out of topics before the last round
            if me.final is None:
                me.final = summarize(appraise(me.twin, make_ctx(me, other, cfg.rounds, transcript), APPRAISAL_ITEMS))
        out = {"transcript": [a.as_dict() for a in transcript], "sides": {}}
        for me, other in ((A, B), (B, A)):
            mine = [a for a in transcript if a.speaker == me.person.pid and a.kind in ("ASK", "DISCLOSE", "DISCUSS")]
            out["sides"][me.person.pid] = {
                "bigfive": me.b.tolist(), "kappa": me.kappas,
                "n_ask": sum(a.kind == "ASK" for a in mine), "n_tell": sum(a.kind != "ASK" for a in mine),
                "abstract_share": float(np.mean([BANK[a.item_id].group in ("self", "preferences") for a in mine]))
                if mine else float("nan"),
                "partner": other.person.pid, "a0": me.a0, "a_traj": me.traj, "p_dec": me.p_dec, "like": me.like,
                "final": me.final, "a2a": a2a[me.person.pid], "depth_reached": me.depth_cap,
                "n_learned": len(me.belief.known) - len(public_items(other.person)),
                "belief_err_prior": prior_err[me.person.pid],
                "belief_err_final": me.belief.abs_error(other.person.answers),
            }
        return out

    def _update(self, me: Side, t: int) -> None:
        cfg = self.cfg
        target = float(logit(me.p_dec[-1]))
        rising = target >= me.ell
        k = kappa(cfg.kappa_plus if rising else cfg.kappa_minus,
                  np.asarray(cfg.beta_plus if rising else cfg.beta_minus), cfg.beta_delta, me.b, t, cfg.rounds,
                  cfg.kappa_clip)
        me.kappas.append(k)
        me.ell = me.ell + k * (target - me.ell)
        a = float(np.clip(sigmoid(me.ell), self.cfg.eps_a, 1 - self.cfg.eps_a))
        me.ell = float(logit(a))
        me.traj.append(a)

    def _emit(self, act: Act, A: Side, B: Side, transcript: list[Act]) -> None:
        transcript.append(act)
        A.twin.observe(act)
        B.twin.observe(act)

    def _play(self, act: Act, sp: Side, ls: Side, rnd: int, transcript: list[Act]) -> None:
        k = act.item_id
        if act.kind == "ASK":
            act.text = act.text or act_phrase("ASK", k, None)
            self._emit(act, sp, ls, transcript)
            v, src = self.reveal(ls, k, make_ctx(ls, sp, rnd, transcript))
            ans = Act(rnd, ls.person.pid, "ANSWER", k, v, src, act_phrase("ANSWER", k, v))
            self._emit(ans, sp, ls, transcript)
            sp.belief.learn(k, v)
            return
        v, src = self.reveal(sp, k, make_ctx(sp, ls, rnd, transcript))
        act.value, act.source = v, src
        act.text = act.text or act_phrase(act.kind, k, v)
        self._emit(act, sp, ls, transcript)
        ls.belief.learn(k, v)
        if act.kind == "DISCUSS":
            v2, src2 = self.reveal(ls, k, make_ctx(ls, sp, rnd, transcript))
            ans = Act(rnd, ls.person.pid, "ANSWER", k, v2, src2, act_phrase("ANSWER", k, v2))
            self._emit(ans, sp, ls, transcript)
            sp.belief.learn(k, v2)
