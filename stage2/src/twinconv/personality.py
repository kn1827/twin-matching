"""Optional Big Five personality that shapes how a twin talks and how fast its affinity moves.

Each trait is a centred score b in [-1, 1] (O, C, E, A, N; positive = high). b = 0 means "unknown": the twin
then talks and updates affinity at the population level, exactly as without personality.

Affinity (proposal 4.2):  kappa^{+-}_{i,t} = kappa^{+-} * exp(beta^{+-} . b_i - beta_delta * b_i^C * t / T)
    expected signs (pre-registered, sizes in config/params.yaml):
    E  warms up faster: beta+_E > 0
    A  sees the partner more kindly: beta+_A > 0, beta-_A < 0
    N  reacts more to bad impressions: beta-_N > 0
    C  settles its impression early: beta_delta > 0 (kappa shrinks over the date)
Style (proposal 3): turn-policy weights only, never steering or LoRA:
    E  high E tells about itself more (DISCLOSE / DISCUSS), low E asks more (ASK)
    O  high O prefers abstract topics (self-ratings, preferences), low O concrete ones (interests, habits)
    C  low C follows the topic the partner just opened, high C keeps its own order
    A, N  wording only (one line in the twin's prompt); no policy weight

Columbia has no personality measure. The repo's personality data is an LLM-inferred Big Five proxy
(datavastage1/, qwen3.5:9b, from interests and partner preferences only), not BFI answers.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRAITS = ("O", "C", "E", "A", "N")
NAMES = {"O": ("open to new experiences", "conventional"), "C": ("organised and planful", "spontaneous"),
         "E": ("outgoing and talkative", "reserved and quiet"), "A": ("warm and agreeable", "critical and blunt"),
         "N": ("easily worried", "calm and even-tempered")}
ABSTRACT_GROUPS = {"self", "preferences"}                          # O: abstract topics; the rest are concrete
TELL_KINDS = {"DISCLOSE", "DISCUSS"}
O, C, E, A, N = range(5)


@dataclass(frozen=True)
class Personality:
    b: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    source: str = "none"

    @property
    def vec(self) -> np.ndarray:
        return np.asarray(self.b, float)

    @property
    def known(self) -> bool:
        return bool(np.any(self.vec != 0))

    @staticmethod
    def from_scores(scores: dict[str, float], source: str = "scores") -> "Personality":
        """Raw 0-1 trait scores (e.g. BFI-10 rescaled) -> centred scores; missing traits stay 0."""
        return Personality(tuple(float(np.clip(2 * scores[t] - 1, -1, 1)) if t in scores else 0.0 for t in TRAITS),
                           source)

    def describe(self) -> str:
        """One prompt line, only for traits the person clearly leans on (|b| >= 0.2)."""
        parts = [f"{'very' if abs(v) >= 0.6 else 'rather'} {NAMES[t][0 if v > 0 else 1]}"
                 for t, v in zip(TRAITS, self.b) if abs(v) >= 0.2]
        return f"My personality: I am {', '.join(parts)}; I talk and react on a date accordingly." if parts else ""


NONE = Personality()


def load_bigfive_proxy(path: Path, min_runs: int = 2) -> dict[str, Personality]:
    """Big Five proxy runs (JSONL, one record per iid x run) -> Personality per Columbia iid (= Stage 1 pid).

    Per trait: mean score over runs that gave one, kept only if >= `min_runs` runs did (the rule of
    datavastage1/GNWT-TM/README_step2.md). Centred score = (2 * mean - 1) * mean confidence, so weakly
    supported inferences shrink toward 0 (population level). Persons with no valid trait are left out."""
    scores: dict[int, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "success":
            continue
        for t, d in (r.get("result") or {}).items():
            if t in TRAITS and isinstance(d, dict) and d.get("score") is not None:
                scores[int(r["iid"])][t].append((float(d["score"]), float(d.get("confidence") or 0.0)))
    out = {}
    for iid, by_t in scores.items():
        b = []
        for t in TRAITS:
            v = by_t.get(t, [])
            if len(v) >= min_runs:
                s, c = np.mean(v, axis=0)
                b.append(float(np.clip((2 * s - 1) * c, -1, 1)))
            else:
                b.append(0.0)
        if any(b):
            out[str(iid)] = Personality(tuple(b), "LLM Big Five proxy")
    return out


def kappa(base: float, beta: np.ndarray, beta_delta: float, b: np.ndarray, t: int, T: int,
          clip: tuple[float, float]) -> float:
    """Update rate of one side at round t (base = kappa+ when rising, kappa- when falling)."""
    k = base * np.exp(float(np.dot(beta, b)) - beta_delta * b[C] * t / max(T, 1))
    return float(np.clip(k, *clip))


def style_weight(b: np.ndarray, kind: str, group: str, partner_group: str | None, gamma: float) -> float:
    """Multiplier on the information value of a candidate act; exactly 1 when b = 0."""
    w = b[E] if kind in TELL_KINDS else -b[E] if kind == "ASK" else 0.0
    w += b[O] if group in ABSTRACT_GROUPS else -b[O]
    if partner_group is not None and group == partner_group:
        w -= b[C]                                                 # low C follows the partner's topic
    return float(np.exp(gamma * w))
