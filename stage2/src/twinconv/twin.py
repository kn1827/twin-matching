"""The twin: one person, prompted with their own pre-date answers (proposal 4.2).

Persona-prompted base model, the design Ye et al. (2026b) found best among their variants; no LoRA, no
steering. Every answer is a distribution read from the option probabilities (llm.choice_probs).
Information rules enforced here:
  * real value wins: an item the person answered is returned as that answer, the LLM is not asked;
  * gate: the twin sees only profile items of the partner that were public or heard (never appraisal
    items, ratings or decisions).
Optional Big Five adds one line to the backstory; the engine uses the same scores for turn style and kappa.
"""

from __future__ import annotations

import numpy as np

from twinconv.contract import Act, AnswerDist, Ctx, Item
from twinconv.itembank import BANK, PersonRecord
from twinconv.personality import NONE, Personality
from twinconv.text import backstory, render_known

SYSTEM = ("You are simulating one specific real person on a speed date. Answer exactly as this person would, "
          "given their backstory. Do not explain.")
WINDOW = 6                                     # last acts shown when the twin picks its own turn


def gate(known: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in known.items() if k in BANK and BANK[k].visibility != "appraisal"}


def describe(a: Act) -> str:
    topic = BANK[a.item_id].stem.rstrip("?")
    return {"ASK": f"Ask your date: {topic}", "DISCLOSE": f"Tell your date about yourself: {topic}",
            "DISCUSS": f"Talk about this together: {topic}"}.get(a.kind, a.kind)


class PersonaTwin:
    def __init__(self, person: PersonRecord, llm, personality: Personality = NONE):
        self.person, self.llm, self.personality = person, llm, personality
        self.twin_id = person.pid
        self.story = " ".join(s for s in (backstory(person), personality.describe()) if s)

    def reset(self, ctx: Ctx) -> None:          # stateless between questions
        pass

    def observe(self, act: Act) -> None:
        pass

    def answer(self, item: Item, ctx: Ctx) -> AnswerDist:
        if item.item_id in self.person.answers:
            return AnswerDist.point(item, self.person.answers[item.item_id])
        x = f"Situation: {ctx.setting} (turn {ctx.turn})."
        if item.visibility == "appraisal":
            x += f"\nWhat you know about your date so far:\n{render_known(gate(ctx.partner_known))}"
        p = self.llm.choice_probs(SYSTEM, f"Backstory: {self.story}\n\n{x}\n\nQuestion: {item.stem}", item.options)
        return AnswerDist(item.item_id, np.asarray(p, float), "predicted")

    def appraise(self, items: list[Item], ctx: Ctx) -> dict[str, AnswerDist]:
        return {it.item_id: self.answer(it, ctx) for it in items}

    def speak(self, ctx: Ctx, candidates: list[Act]) -> Act:
        """Ablation `--policy twin`: the twin picks its own next act."""
        recent = [f"{'Me' if a.speaker == ctx.self_id else 'My date'}: {a.text}"
                  for a in ctx.transcript[-WINDOW:] if a.text]
        x = (f"Situation: {ctx.setting} (turn {ctx.turn}).\nWhat you know about your date:\n"
             f"{render_known(gate(ctx.partner_known))}\n\nRecent conversation:\n" + ("\n".join(recent) or "(none)")
             + "\n\nWhat do you do next?")
        p = self.llm.choice_probs(SYSTEM, f"Backstory: {self.story}\n\n{x}", [describe(a) for a in candidates])
        return candidates[int(np.argmax(p))]
