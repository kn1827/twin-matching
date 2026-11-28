"""Heaviest design: generative agent (Park, O'Brien, Cai, Morris, Liang & Bernstein, 2023, "Generative
Agents: Interactive Simulacra of Human Behavior", UIST '23).

Architecture, as in the paper, on top of one frozen LLM:
* memory stream  every profile sentence, every event of the date and every reflection is a natural-language
                 memory with a creation time, a last-access time and an LLM-rated importance (1-10);
* retrieval      score = recency + importance + relevance, each min-max normalised over the stream
                 (recency = decay ** ticks since last access; relevance = cosine of embeddings); top-k;
* reflection     once the summed importance of new observations passes a threshold, the agent asks itself
                 for high-level insights over its recent memories and stores them as memories;
* planning       at the start of the date the agent writes a short plan, stored as a memory and used when
                 it chooses its turns.
Native interface (text in, probabilities / {"choice", "text"} out); the framework's processors adapt it.

Adaptation to the speed-dating framework (documented, not in the paper): the sandbox clock is the event
counter; the profile is seeded as memories; the reflection threshold is scaled from 150 (a simulated day)
to `reflect_threshold` (default 25, about one reflection per date); a turn is chosen among the options the
framework offers, shortlisted to the `n_options` most relevant to the plan and the last thing said.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass

import numpy as np

from twinconv.adapter import TwinSpec
from twinconv.llm import parse_lines

SYSTEM = ("You are a generative agent simulating one specific real person on a speed date. Stay in character; "
          "base everything on the person's memories.")
IMPORTANCE_PROMPT = ("On the scale of 1 to 10, where 1 is purely mundane (e.g., brushing teeth, making bed) and 10 is "
                     "extremely poignant (e.g., a break up, college acceptance), rate the likely poignancy of the "
                     "following piece of memory.\nMemory: {m}")
TEN = tuple(str(k) for k in range(1, 11))


class HashEmbedder:
    """Dependency-free bag-of-words embedding (hashed unigrams + bigrams, L2-normalised)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def __call__(self, text: str) -> np.ndarray:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        v = np.zeros(self.dim)
        for t in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
            v[int(hashlib.md5(t.encode()).hexdigest()[:8], 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


class STEmbedder:
    """sentence-transformers embedding (`--embed st:<model>`), as in the paper's use of LLM embeddings."""

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, text: str) -> np.ndarray:
        if text not in self.cache:
            self.cache[text] = np.asarray(self.m.encode(text, normalize_embeddings=True), float)
        return self.cache[text]


def make_embedder(spec: str = "hash"):
    return STEmbedder(spec.split(":", 1)[1]) if spec.startswith("st:") else HashEmbedder()


@dataclass
class Memory:
    text: str
    kind: str              # profile | observation | reflection | plan
    created: int
    last_access: int
    importance: float
    emb: np.ndarray


class GenerativeAgentTwin:
    SPEC = TwinSpec("agent", frozenset({"L0", "L1", "L2"}), input_format="prompt", output_format="probs")

    def __init__(self, profile: str, llm, embedder=None, k_retrieve: int = 8, decay: float = 0.995,
                 reflect_threshold: float = 25.0, n_insights: int = 3, n_options: int = 8, **_):
        self.llm = llm
        self.embed = embedder or HashEmbedder()
        self.k, self.decay, self.n_options = k_retrieve, decay, n_options
        self.reflect_threshold, self.n_insights = reflect_threshold, n_insights
        self.summary = profile
        self.clock = 0
        sentences = [s.strip() + "." for s in profile.split(". ") if s.strip()]
        self._seed = [self._memory(s.rstrip(".") + ".", "profile") for s in sentences]
        self.memories: list[Memory] = []
        self.plan = ""
        self._since_reflect = 0.0
        self.n_reflections = 0

    # ------------------------------------------------------------------------------------- memory stream
    def importance(self, text: str) -> float:
        p = self.llm.choice_probs(SYSTEM, IMPORTANCE_PROMPT.format(m=text), TEN)
        return float(np.dot(p, np.arange(1, 11)))

    def _memory(self, text: str, kind: str) -> Memory:
        return Memory(text, kind, self.clock, self.clock, self.importance(text), self.embed(text))

    def add(self, text: str, kind: str) -> Memory:
        m = self._memory(text, kind)
        self.memories.append(m)
        return m

    def retrieve(self, query: str, k: int | None = None) -> list[Memory]:
        if not self.memories:
            return []
        q = self.embed(query)
        rec = np.array([self.decay ** (self.clock - m.last_access) for m in self.memories])
        imp = np.array([m.importance for m in self.memories])
        rel = np.array([float(np.dot(q, m.emb)) for m in self.memories])

        def mm(x):
            r = x.max() - x.min()
            return (x - x.min()) / r if r > 0 else np.ones_like(x)

        score = mm(rec) + mm(imp) + mm(rel)
        top = np.argsort(-score, kind="stable")[: (k or self.k)]
        for i in top:
            self.memories[i].last_access = self.clock
        return [self.memories[i] for i in sorted(top)]

    def reflect(self) -> None:
        recent = sorted(self.memories, key=lambda m: m.created)[-15:]
        listing = "\n".join(f"- {m.text}" for m in recent)
        txt = self.llm.generate(SYSTEM, f"Memories:\n{listing}\n\nWhat are {self.n_insights} most salient high-level "
                                f"insights you can infer from these statements, about your date and about how well "
                                f"the two of you fit? One per line.", max_tokens=150)
        for s in parse_lines(txt, self.n_insights):
            self.add(s, "reflection")
        self._since_reflect = 0.0
        self.n_reflections += 1

    def _context(self, query: str) -> str:
        return "\n".join(f"- {m.text}" for m in self.retrieve(query))

    # ------------------------------------------------------------------------------------ native interface
    def reset(self, situation: str) -> None:
        self.clock = 0
        self.memories = copy.deepcopy(self._seed)
        self._since_reflect, self.n_reflections = 0.0, 0
        self.add(f"I just sat down with my date. {situation.replace(chr(10), ' ')}", "observation")
        self.plan = self.llm.generate(
            SYSTEM, f"{self.summary}\n\n{situation}\n\nWrite a short plan for this date in 2-3 lines: what do you "
                    f"want to find out about your date, and what do you want to share about yourself?", max_tokens=100)
        if self.plan:
            self.add(f"My plan for this date: {self.plan}", "plan")

    def observe(self, event: str) -> None:
        self.clock += 1
        m = self.add(event, "observation")
        self._since_reflect += m.importance
        if self._since_reflect >= self.reflect_threshold:
            self.reflect()

    def answer(self, prompt: str, options: list[str]):
        return self.llm.choice_probs(SYSTEM, f"{self.summary}\n\nRelevant memories:\n{self._context(prompt)}\n\n{prompt}",
                                     options)

    def appraise(self, questions: list[tuple[str, list[str]]]):
        return [self.answer(p, o) for p, o in questions]

    def speak(self, prompt: str, options: list[str]) -> dict:
        q = self.embed(f"{self.plan} {prompt[-300:]}")
        rel = [float(np.dot(q, self.embed(o))) for o in options]
        keep = sorted(np.argsort(-np.asarray(rel), kind="stable")[: self.n_options])     # shortlist, original order
        full = f"{self.summary}\n\nRelevant memories:\n{self._context(self.plan + ' ' + prompt[-300:])}\n\n{prompt}"
        pick = keep[int(np.argmax(self.llm.choice_probs(SYSTEM, full, [options[i] for i in keep])))]
        text = self.llm.generate(SYSTEM, f"{full}\n\nYou decided to: {options[pick]}. Write what you say, in one or "
                                         f"two natural sentences, in first person.", max_tokens=70)
        return {"choice": int(pick), "text": text}
