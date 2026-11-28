"""Text shared by every design: the person's first-person backstory and the rendering of what is known
about the partner. Keeping it shared means two designs differ only in their architecture, not wording."""

from __future__ import annotations

from twinconv.itembank import BANK, PROFILE_ITEMS, PersonRecord


def statements(person: PersonRecord) -> list[str]:
    """One first-person sentence per observed pre-date answer, in item-bank order."""
    out = []
    for it in PROFILE_ITEMS:
        if it.item_id in person.answers and it.say:
            s = it.say.format(v=it.options[person.answers[it.item_id]])
            out.append(s[0].upper() + s[1:] + ".")
    return out


def backstory(person: PersonRecord) -> str:
    """Argyle et al. (2023) style first-person backstory built from the person's own answers."""
    return f"I am a {person.describe_gender()} at a speed dating event. " + " ".join(statements(person))


def render_known(known: dict[str, int]) -> str:
    """What one side knows about the other: '- <question> -> <answer>' lines, item-bank order."""
    lines = []
    for it in PROFILE_ITEMS:
        if it.item_id in known:
            lines.append(f"- {it.stem} -> {it.options[known[it.item_id]]}")
    return "\n".join(lines) if lines else "(nothing yet)"


def act_phrase(kind: str, item_id: str | None, value: int | None) -> str:
    """Template wording of an act (the shared narrator; no LLM)."""
    if kind == "GREET":
        return "Hi, nice to meet you!"
    it = BANK[item_id]
    topic = it.stem.rstrip("?")
    if kind == "ASK":
        return f"Can I ask you: {it.stem[0].lower() + it.stem[1:]}"
    v = it.options[value] if value is not None else "?"
    said = it.say.format(v=v) if it.say else f"{topic}: {v}"
    if kind == "DISCUSS":
        return f"Let's talk about that. For me, {said}."
    return said[0].upper() + said[1:] + "."
