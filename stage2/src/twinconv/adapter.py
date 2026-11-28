"""The two processors that sandwich any twin, so the twin's own code never changes.

    engine (Item, Ctx, Act)  ->  InputProcessor  ->  twin, native format  ->  OutputProcessor  ->  AnswerDist / Act

A twin only declares a `TwinSpec`: the input format it reads, the output format it returns, its native
answer scale and its capabilities. The native twin object exposes some of
    answer(x, options) -> raw          (required)
    appraise([(x, options), ...]) -> [raw, ...]   observe(event)   reset(situation)   speak(x, options) -> raw
and is built from `InputProcessor.profile(person)`. `AdaptedTwin` turns that into the framework's `Twin`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from twinconv.contract import Act, AnswerDist, Ctx, Item
from twinconv.itembank import BANK, PROFILE_ITEMS, PersonRecord
from twinconv.llm import LETTERS
from twinconv.text import backstory, render_known

INPUT_FORMATS = ("prompt", "record")                    # text prompt | JSON-ready dict
OUTPUT_FORMATS = ("probs", "letter", "number", "json")  # what the twin returns; "json" = any of the others inside a dict


@dataclass(frozen=True)
class TwinSpec:
    design: str
    capabilities: frozenset[str]
    input_format: str = "prompt"
    output_format: str = "probs"
    scale: tuple[float, float] | None = None   # native numeric range of "number" answers, e.g. (1, 5)
    window: int = 6                            # last acts shown to the twin when it chooses a turn

    def __post_init__(self):
        assert self.input_format in INPUT_FORMATS, self.input_format
        assert self.output_format in OUTPUT_FORMATS, self.output_format


# ------------------------------------------------------------------------------------------ input side
class InputProcessor:
    def __init__(self, spec: TwinSpec):
        self.spec = spec

    def gate(self, ctx: Ctx) -> dict[str, int]:
        """Information gate: only profile items the twin may know about the partner (never appraisal / labels)."""
        return {k: v for k, v in ctx.partner_known.items() if k in BANK and BANK[k].visibility != "appraisal"}

    def profile(self, person: PersonRecord):
        if self.spec.input_format == "prompt":
            return backstory(person)
        return {"gender": person.describe_gender(),
                "answers": {it.item_id: it.options[person.answers[it.item_id]]
                            for it in PROFILE_ITEMS if it.item_id in person.answers}}

    def situation(self, ctx: Ctx):
        known = self.gate(ctx)
        if self.spec.input_format == "prompt":
            return f"Situation: {ctx.setting}.\nWhat you can see about your date:\n{render_known(known)}"
        return {"situation": ctx.setting, "partner": self._partner(known)}

    def question(self, item: Item, ctx: Ctx):
        known = self.gate(ctx) if item.visibility == "appraisal" else {}
        if self.spec.input_format == "prompt":
            x = f"Situation: {ctx.setting} (turn {ctx.turn})."
            if item.visibility == "appraisal":
                x += f"\nWhat you know about your date so far:\n{render_known(known)}"
            return x + f"\n\nQuestion: {item.stem}", list(item.options)
        return {"situation": ctx.setting, "turn": ctx.turn, "partner": self._partner(known),
                "item_id": item.item_id, "question": item.stem}, list(item.options)

    def speak(self, ctx: Ctx, candidates: list[Act]):
        opts = [describe(a) for a in candidates]
        recent = [f"{'Me' if a.speaker == ctx.self_id else 'My date'}: {a.text}"
                  for a in ctx.transcript[-self.spec.window:] if a.text]
        known = self.gate(ctx)
        if self.spec.input_format == "prompt":
            x = (f"Situation: {ctx.setting} (turn {ctx.turn}).\nWhat you know about your date:\n{render_known(known)}"
                 f"\n\nRecent conversation:\n" + ("\n".join(recent) or "(none)") + "\n\nWhat do you do next?")
            return x, opts
        return {"situation": ctx.setting, "turn": ctx.turn, "partner": self._partner(known), "recent": recent}, opts

    def event(self, act: Act, self_id: str):
        if self.spec.input_format == "prompt":
            return f"{'I' if act.speaker == self_id else 'My date'} said: \"{act.text}\""
        return {"speaker": "me" if act.speaker == self_id else "date", "kind": act.kind, "item_id": act.item_id,
                "answer": None if act.value is None else BANK[act.item_id].options[act.value], "text": act.text}

    @staticmethod
    def _partner(known: dict[str, int]) -> dict[str, str]:
        return {k: BANK[k].options[v] for k, v in known.items()}


def describe(a: Act) -> str:
    topic = BANK[a.item_id].stem.rstrip("?")
    return {"ASK": f"Ask your date: {topic}", "DISCLOSE": f"Tell your date about yourself: {topic}",
            "DISCUSS": f"Talk about this together: {topic}"}.get(a.kind, a.kind)


# ----------------------------------------------------------------------------------------- output side
class OutputProcessor:
    def __init__(self, spec: TwinSpec):
        self.spec = spec
        self.flags: Counter = Counter()          # parse problems, reported in the run manifest

    def dist(self, raw, item: Item) -> AnswerDist:
        p = self._probs(raw, item)
        if p is None:
            self.flags["unparsed"] += 1
            return AnswerDist(item.item_id, np.full(len(item.options), 1 / len(item.options)), "predicted",
                              rationale=f"unparsed output: {str(raw)[:60]}")
        return AnswerDist(item.item_id, p, "predicted")

    def act(self, raw, candidates: list[Act]) -> Act:
        text = None
        if isinstance(raw, dict):
            text = raw.get("text") or raw.get("say")
            raw = raw.get("choice", raw.get("answer"))
        k = self._index(raw, [describe(a) for a in candidates])
        if k is None:
            self.flags["unparsed_turn"] += 1
            k = 0
        out = Act(candidates[k].turn, candidates[k].speaker, candidates[k].kind, candidates[k].item_id)
        out.text = text
        return out

    # -- parsers ----------------------------------------------------------------------------------
    def _probs(self, raw, item: Item) -> np.ndarray | None:
        n = len(item.options)
        if isinstance(raw, dict):
            for key in ("probs", "p", "distribution"):
                if key in raw:
                    return self._probs(raw[key], item)
            for key in ("answer", "choice", "option", "score", "value"):
                if key in raw:
                    return self._probs(raw[key], item)
            return None
        if isinstance(raw, (list, tuple, np.ndarray)):
            p = np.asarray(raw, float).ravel()
            if len(p) != n or not np.all(np.isfinite(p)) or (p < 0).any() or p.sum() <= 0:
                self.flags["bad_vector"] += 1
                return None
            return p / p.sum()
        if isinstance(raw, (int, float, np.number)) and not isinstance(raw, bool):
            return self._number(float(raw), item)
        if isinstance(raw, str):
            s = raw.strip()
            if s[:1] in "{[":
                try:
                    return self._probs(json.loads(s), item)
                except json.JSONDecodeError:
                    pass
            k = self._index(s, item.options)
            if k is not None:
                return np.eye(n)[k]
            if re.fullmatch(r"-?\d+(\.\d+)?", s):
                return self._number(float(s), item)
        return None

    def _number(self, v: float, item: Item) -> np.ndarray | None:
        """A native score on scale (lo, hi) -> point mass on the nearest option of an ordinal item."""
        if not item.ordinal or self.spec.scale is None:
            return None
        lo, hi = self.spec.scale
        vals = np.asarray(item.values)
        target = vals.min() + (np.clip(v, lo, hi) - lo) / (hi - lo) * (vals.max() - vals.min())
        return np.eye(len(vals))[int(np.argmin(np.abs(vals - target)))]

    @staticmethod
    def _index(raw, options) -> int | None:
        if isinstance(raw, (int, np.integer)) and not isinstance(raw, bool):
            return int(raw) if 0 <= raw < len(options) else None
        if not isinstance(raw, str):
            return None
        s = raw.strip().rstrip(".").strip()
        if len(s) == 1 and s.upper() in LETTERS[:len(options)]:
            return LETTERS.index(s.upper())
        low = s.lower()
        hits = [k for k, o in enumerate(options) if o.lower() == low] or \
               [k for k, o in enumerate(options) if o.lower() in low]
        return hits[0] if len(hits) == 1 else None


# ------------------------------------------------------------------------------------------- the sandwich
class AdaptedTwin:
    """Any native twin + its spec, seen by the engine as a `Twin` (contract.py)."""

    def __init__(self, native, spec: TwinSpec, person: PersonRecord):
        self.native, self.spec, self.person = native, spec, person
        self.twin_id, self.design, self.capabilities = person.pid, spec.design, spec.capabilities
        self.inp, self.out = InputProcessor(spec), OutputProcessor(spec)

    def reset(self, ctx: Ctx) -> None:
        if hasattr(self.native, "reset"):
            self.native.reset(self.inp.situation(ctx))

    def observe(self, act: Act) -> None:
        if hasattr(self.native, "observe"):
            self.native.observe(self.inp.event(act, self.twin_id))

    def answer(self, item: Item, ctx: Ctx) -> AnswerDist:
        if item.item_id in self.person.answers:            # the person's real answer always wins
            return AnswerDist.point(item, self.person.answers[item.item_id])
        return self.out.dist(self.native.answer(*self.inp.question(item, ctx)), item)

    def appraise(self, items: list[Item], ctx: Ctx) -> dict[str, AnswerDist]:
        if "L1" in self.capabilities and hasattr(self.native, "appraise"):
            raws = self.native.appraise([self.inp.question(it, ctx) for it in items])
            return {it.item_id: self.out.dist(r, it) for it, r in zip(items, raws)}
        return {it.item_id: self.answer(it, ctx) for it in items}

    def speak(self, ctx: Ctx, candidates: list[Act]) -> Act:
        return self.out.act(self.native.speak(*self.inp.speak(ctx, candidates)), candidates)

    @property
    def n_reflections(self):
        return getattr(self.native, "n_reflections", None)
