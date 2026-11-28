"""Lightest design: persona prompt / "silicon sampling" (Argyle, Busby, Fulda, Gubler, Rytting & Wingate,
2023, "Out of One, Many: Using Language Models to Simulate Human Samples", Political Analysis 31(3)).

Native twin: built from a first-person backstory; each question is a fresh, stateless prompt; the answer
is the next-token probability of each option. Nothing trained, nothing remembered. Speaks the native
format declared in SPEC; the framework's processors adapt everything else (adapter.py).
"""

from __future__ import annotations

from twinconv.adapter import TwinSpec

SYSTEM = ("You are simulating one specific real person. Answer each question exactly as this person would, "
          "given their backstory. Do not explain.")


class PersonaTwin:
    SPEC = TwinSpec("persona", frozenset({"L0"}), input_format="prompt", output_format="probs")

    def __init__(self, profile: str, llm, **_):
        self.story, self.llm = profile, llm

    def answer(self, prompt: str, options: list[str]):
        return self.llm.choice_probs(SYSTEM, f"Backstory: {self.story}\n\n{prompt}", options)
