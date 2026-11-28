"""The contract every twin design meets, and the structured objects the conversation engine exchanges.

A twin is anything that answers `Item`s for one person (capability L0). It may also appraise a partner
(L1) and choose / phrase its own turns (L2); when it does not, the engine fills in with the same shared
components for every design, so two designs are compared with everything else held fixed.

Scoring reads `AnswerDist.probs` only. Free text (`Act.text`, `AnswerDist.rationale`) is for display and for
twins that keep text memories; it never enters a score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

ACT_KINDS = ("GREET", "ASK", "ANSWER", "DISCLOSE", "DISCUSS")
VISIBILITY = ("public", "disclosable", "private", "appraisal")
# public       seen when the two people sit down (age, race, field of study)
# disclosable  reaches the partner only if spoken in the conversation
# private      deep items (stated mate preferences): disclosable only once the depth tier allows it
# appraisal    the twin's judgement of the partner (like, attr, ..., dec); no person value exists for it in the
#              item bank: the real post-date ratings / decisions are labels and never reach a twin
CAPABILITIES = ("L0", "L1", "L2")


@dataclass(frozen=True)
class Item:
    item_id: str
    stem: str                         # question as asked of the person ("How much do you enjoy hiking?")
    options: tuple[str, ...]
    group: str                        # public | interests | habits | self | preferences | appraisal
    visibility: str
    depth: int                        # 1 shallow ... 3 deep (social penetration tier)
    values: tuple[float, ...] = ()    # numeric value of each option (ordinal items); empty for categorical
    say: str = ""                     # first-person phrase template, "{v}" = option text ("I enjoy hiking {v}")

    @property
    def ordinal(self) -> bool:
        return len(self.values) == len(self.options)


@dataclass
class AnswerDist:
    item_id: str
    probs: np.ndarray                 # over Item.options, sums to 1
    source: str                       # observed (the person's real pre-date answer) | predicted (twin)
    rationale: str | None = None

    def mean(self, item: Item) -> float:
        if not item.ordinal:
            return float("nan")
        return float(np.dot(self.probs, item.values))

    @property
    def mode(self) -> int:
        return int(np.argmax(self.probs))

    @staticmethod
    def point(item: Item, k: int, source: str = "observed") -> "AnswerDist":
        p = np.zeros(len(item.options))
        p[k] = 1.0
        return AnswerDist(item.item_id, p, source)


@dataclass
class Act:
    turn: int
    speaker: str                      # person id of the speaker
    kind: str                         # one of ACT_KINDS
    item_id: str | None = None
    value: int | None = None          # option index revealed by this act (ANSWER / DISCLOSE / DISCUSS)
    source: str | None = None         # observed | predicted, for the revealed value
    text: str | None = None

    def as_dict(self) -> dict:
        return {"turn": self.turn, "speaker": self.speaker, "kind": self.kind, "item": self.item_id,
                "value": self.value, "source": self.source, "text": self.text}


@dataclass
class Ctx:
    """Everything a twin may see at one moment of the date."""
    setting: str
    self_id: str
    partner_id: str
    turn: int
    partner_known: dict[str, int] = field(default_factory=dict)   # item_id -> option seen or heard
    transcript: list[Act] = field(default_factory=list)


@runtime_checkable
class Twin(Protocol):
    twin_id: str                      # person id the twin stands for
    design: str                       # registry name, e.g. "persona" or "agent"
    capabilities: frozenset[str]

    def reset(self, ctx: Ctx) -> None:
        """Back to the state before this date (called once per date)."""

    def answer(self, item: Item, ctx: Ctx) -> AnswerDist:
        """L0: distribution of the person's answer to `item` (required)."""

    def appraise(self, items: list[Item], ctx: Ctx) -> dict[str, AnswerDist]:
        """L1: the person's judgement of the partner on the appraisal items (only if "L1" in capabilities)."""

    def speak(self, ctx: Ctx, candidates: list[Act]) -> Act:
        """L2: pick one of the candidate acts and phrase it (only if "L2" in capabilities)."""

    def observe(self, act: Act) -> None:
        """Receive an act of the date (own or partner's); stateless twins ignore it."""


def check_twin(twin) -> list[str]:
    """Contract conformance problems of `twin` (empty list = conforms)."""
    problems = []
    for attr in ("twin_id", "design", "capabilities"):
        if not hasattr(twin, attr):
            problems.append(f"missing attribute {attr}")
    caps = set(getattr(twin, "capabilities", ()))
    if "L0" not in caps:
        problems.append("capability L0 is required")
    if caps - set(CAPABILITIES):
        problems.append(f"unknown capabilities {sorted(caps - set(CAPABILITIES))}")
    need = {"L0": ("answer", "reset", "observe"), "L1": ("appraise",), "L2": ("speak",)}
    for cap, methods in need.items():
        if cap in caps:
            problems += [f"{cap} declared but {m}() missing" for m in methods if not callable(getattr(twin, m, None))]
    return problems
