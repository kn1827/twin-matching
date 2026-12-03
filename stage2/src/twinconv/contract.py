"""The structured objects the conversation engine exchanges, and the interface of a twin (twin.py).

Scoring reads `AnswerDist.probs` only. Free text (`Act.text`, `AnswerDist.rationale`) is for display and for
twins that keep text memories; it never enters a score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

ACT_KINDS = ("GREET", "ASK", "ANSWER", "DISCLOSE", "DISCUSS")
VISIBILITY = ("public", "disclosable", "private", "style", "appraisal")
# public       seen when the two people sit down (age, race, field of study)
# disclosable  reaches the partner only if spoken in the conversation
# private      deep items (stated mate preferences): disclosable only once the depth tier allows it
# style        the person's self-ratings (attractive ... ambitious): never said; they shape how the twin talks,
#              so the partner can only perceive them through the conversation
# appraisal    how the partner comes across on the six aspects, judged by the twin from the conversation; no
#              person value exists for it: the real post-date ratings / decisions are labels and never reach a twin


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
    history: str = ""                                           # own rating habit on earlier dates tonight


class Twin(Protocol):
    twin_id: str                      # person id the twin stands for

    def reset(self, ctx: Ctx) -> None:
        """Back to the state before this date (called once per date)."""

    def answer(self, item: Item, ctx: Ctx) -> AnswerDist:
        """Distribution of the person's answer to `item`; the real answer when the person gave one."""

    def appraise(self, items: list[Item], ctx: Ctx) -> dict[str, AnswerDist]:
        """How the partner comes across on the appraisal items, judged from the whole conversation so far."""

    def say(self, act: Act, ctx: Ctx) -> str:
        """The act in the person's own words, in the manner their self-ratings imply (content unchanged)."""

    def speak(self, ctx: Ctx, candidates: list[Act]) -> Act:
        """Pick one of the candidate acts (only under `--policy twin`)."""

    def observe(self, act: Act) -> None:
        """Receive an act of the date (own or partner's)."""
