"""The twin: one person, prompted with their own pre-date answers (proposal 4.2).

Persona-prompted base model, the design Ye et al. (2026b) found best among their variants; no LoRA, no
steering. Every judgement is a distribution read from the option probabilities (llm.choice_probs).

The twin does two things on a date and decides nothing:
  * talks: each act's content is fixed by the engine (a real pre-date answer); the twin only puts it into
    words, in the manner its person's self-ratings imply (`style`: attractive ... ambitious, never stated);
  * perceives: after each round it judges how the partner comes across on the six aspects, from the whole
    conversation so far (every line since the greeting, not only the last round).
Information rules enforced here:
  * real value wins: an item the person answered is returned as that answer, the LLM is not asked;
  * gate: about the partner the twin sees only public items, items heard, and the partner's words (never
    the partner's self-ratings, appraisal items, ratings or decisions).
"""

from __future__ import annotations

import numpy as np

from twinconv.contract import Act, AnswerDist, Ctx, Item
from twinconv.itembank import BANK, PROFILE_ITEMS, TRAITS, PersonRecord
from twinconv.text import backstory, render_known

SYSTEM = ("You are simulating one specific real person on a speed date. Answer exactly as this person would, "
          "given their backstory. Do not explain.")
WINDOW = 6                                     # recent lines shown when the twin speaks or picks its turn
SAY_TOKENS = 60


def gate(known: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in known.items() if k in BANK and BANK[k].visibility not in ("appraisal", "style")}


def describe(a: Act) -> str:
    topic = BANK[a.item_id].stem.rstrip("?")
    return {"ASK": f"Ask your date: {topic}", "DISCLOSE": f"Tell your date about yourself: {topic}",
            "DISCUSS": f"Talk about this together: {topic}"}.get(a.kind, a.kind)


def style(person: PersonRecord) -> str:
    """How the person sees themselves, as a speaking instruction (empty when they gave no self-rating)."""
    parts = [f"{TRAITS[it.item_id[5:]]} {it.options[person.answers[it.item_id]].split(' ')[0]}"
             for it in PROFILE_ITEMS if it.visibility == "style" and it.item_id in person.answers]
    return ("How you see yourself, out of 10: " + ", ".join(parts) + ". Let this show in how you talk; "
            "never state these numbers." if parts else "")


def lines(ctx: Ctx, last: int | None = None) -> str:
    said = [f"{'Me' if a.speaker == ctx.self_id else 'My date'}: {a.text}" for a in ctx.transcript if a.text]
    return "\n".join(said[-last:] if last else said) or "(nothing yet)"


class PersonaTwin:
    def __init__(self, person: PersonRecord, llm):
        self.person, self.llm = person, llm
        self.twin_id = person.pid
        self.story = backstory(person)
        self.style = style(person)

    def reset(self, ctx: Ctx) -> None:          # stateless between questions
        pass

    def observe(self, act: Act) -> None:
        pass

    def answer(self, item: Item, ctx: Ctx) -> AnswerDist:
        if item.item_id in self.person.answers:
            return AnswerDist.point(item, self.person.answers[item.item_id])
        x = f"Situation: {ctx.setting}."
        if item.visibility == "appraisal":
            if ctx.history:
                x += f"\n{ctx.history}"
            x += (f"\nWhat you know about your date:\n{render_known(gate(ctx.partner_known))}"
                  f"\n\nThe whole conversation so far:\n{lines(ctx)}")
        p = self.llm.choice_probs(SYSTEM, f"Backstory: {self.story}\n\n{x}\n\nQuestion: {item.stem}", item.options)
        return AnswerDist(item.item_id, np.asarray(p, float), "predicted")

    def appraise(self, items: list[Item], ctx: Ctx) -> dict[str, AnswerDist]:
        return {it.item_id: self.answer(it, ctx) for it in items}

    def say(self, act: Act, ctx: Ctx) -> str:
        x = (f"Backstory: {self.story}\n{self.style}\n\nSituation: {ctx.setting}.\nRecent conversation:\n"
             f"{lines(ctx, WINDOW)}\n\nSay this to your date in one or two short sentences, in your own voice, "
             f"keeping its content: \"{act.text}\"")
        return self.llm.generate(SYSTEM, x, max_tokens=SAY_TOKENS).strip().strip('"') or act.text

    def speak(self, ctx: Ctx, candidates: list[Act]) -> Act:
        """Ablation `--policy twin`: the twin picks its own next act."""
        x = (f"Situation: {ctx.setting} (turn {ctx.turn}).\nWhat you know about your date:\n"
             f"{render_known(gate(ctx.partner_known))}\n\nRecent conversation:\n{lines(ctx, WINDOW)}"
             "\n\nWhat do you do next?")
        p = self.llm.choice_probs(SYSTEM, f"Backstory: {self.story}\n\n{x}", [describe(a) for a in candidates])
        return candidates[int(np.argmax(p))]
