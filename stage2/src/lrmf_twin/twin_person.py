"""One digital twin per person: identity, persistent state, memory, update without retraining, query, sampling.

A twin (Park et al. 2024; Toubia et al. 2025) is a model of ONE observed person that answers any question as
that person would. Here a twin is split in two parts:

* `TwinPopulation`, shared and frozen: the item side of the statistical signals (LR coefficients, B2 = LR + MF
  item effects and factors V, answer-feature scaling), the item embeddings for memory retrieval and, when the
  LLM engine is attached (`twin_ft.TwinEngine`), the fine-tuned LLM. It is fitted once and never refitted
  when a twin learns something new about its person.
* `PersonTwin`, one per person: identity (pid, demographics), memory (every answer the person gave, with the
  wave / time and the order it was observed in), and the person state derived from the memory: the answer
  feature row a_p used by LR, the person bias c_p and the MF factor u_p (refitted in closed form-like L-BFGS on
  the person's own answers, item side frozen: `t1_base.refit_rows`), plus a log of every update.

`observe()` adds answers to the memory and `refresh()` recomputes the person state. Nothing else changes:
this is the "update / synchronisation" property of a twin (a new answer changes what the twin says next,
without retraining any model). `prompt()` writes the LLM input from the memory (demographics + the answers most
related to the question, retrieved by embedding similarity = the memory-retrieval step of generative agents),
`signals()` gives the statistical inputs (logit LR, logit B2) and `ask()` / `sample()` the twin's answers.
Twins serialise to JSON (`to_dict` / `from_dict`, `save_registry` / `load_registry`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lrmf_twin.data.twin2k import SurveyData, item_target
from lrmf_twin.t1_base import refit_rows
from lrmf_twin.t4_retrieval import normalise


def _theta_masked(comp: dict, J: int) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    if "Theta" not in comp:
        return None, None
    feat = np.asarray(comp["feat_idx"], dtype=int)
    T = comp["Theta"].astype(np.float32).copy()
    T[np.arange(len(feat)), feat] = 0.0          # an item's own answer is never a feature of itself
    return feat, T


@dataclass
class TwinPopulation:
    """Frozen item side shared by every twin of one dataset."""
    items: list
    item_ids: list[str]
    En: np.ndarray                  # (J, e) normalised item embeddings (memory retrieval)
    x_mean: np.ndarray              # (D,) demographic centring
    feat_mu: np.ndarray             # (J,) answer-feature scaling (training cells of the population fit)
    feat_sd: np.ndarray
    item_mean: np.ndarray           # (J,) positive rate on the population's training cells (B0)
    lr: dict                        # b, W, feat, T of the LR baseline
    b2: dict                        # b, W, feat, T, V of B2 = LR + MF (V has 0 columns if MF was rejected)
    lam_c: float
    lam_U: float
    top_k: int = 5
    meta: dict = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return int(self.b2["V"].shape[1])

    @staticmethod
    def from_fits(data: SurveyData, train: np.ndarray, lr_comp: dict, b2_comp: dict, E: np.ndarray,
                  lam_c: float, lam_U: float, top_k: int = 5, meta: dict | None = None) -> "TwinPopulation":
        J = data.shape[1]
        mu, sd = np.zeros(J, np.float32), np.ones(J, np.float32)
        for j, item in enumerate(data.items):
            rows = train[:, j]
            if rows.any():
                x = data.Y[rows, j] if item.kind == "nominal" else data.V[rows, j]
                mu[j], s = float(np.mean(x)), float(np.std(x))
                sd[j] = s if s > 1e-6 else 1.0
        Yt = np.where(train, data.Y, np.nan)
        cnt = train.sum(0)
        item_mean = np.where(cnt > 0, np.nansum(Yt, 0) / np.maximum(cnt, 1), 0.5).astype(np.float32)

        def part(comp, with_v):
            feat, T = _theta_masked(comp, J)
            out = {"b": comp["b"].astype(np.float32), "W": comp["W"].astype(np.float32), "feat": feat, "T": T}
            if with_v:
                out["V"] = comp["V"].astype(np.float32)
            return out

        b2 = part(b2_comp, True)
        if b2_comp.get("U") is None or b2_comp["U"].shape[1] == 0 or b2_comp.get("_lr_only"):
            b2["V"] = np.zeros((J, 0), np.float32)
        return TwinPopulation(list(data.items), [it.item_id for it in data.items], normalise(E).astype(np.float32),
                              data.X_demo.mean(0).astype(np.float32), mu, sd, item_mean, part(lr_comp, False), b2,
                              float(lam_c), float(lam_U), top_k, dict(meta or {}))

    # -- statistical signals of a batch of twins -------------------------------------------------------------
    def _lr_part(self, prm: dict, xd: np.ndarray, A: np.ndarray) -> np.ndarray:
        Z = prm["b"][None, :] + xd @ prm["W"]
        if prm["T"] is not None:
            Z = Z + A[:, prm["feat"]] @ prm["T"]
        return Z.astype(np.float32)

    def refresh(self, twins: list["PersonTwin"]) -> None:
        """Recompute a_p, c_p, u_p of `twins` from their memories (one batched refit, item side frozen)."""
        if not twins:
            return
        J = len(self.items)
        xd = np.stack([t.xd(self) for t in twins])
        A = np.zeros((len(twins), J), np.float32)
        y = np.zeros((len(twins), J), np.float32)
        m = np.zeros((len(twins), J), np.float32)
        for r, t in enumerate(twins):
            for j, (val, yy) in t.memory_arrays().items():
                item = self.items[j]
                x = yy if item.kind == "nominal" else val
                A[r, j] = (x - self.feat_mu[j]) / self.feat_sd[j]
                y[r, j], m[r, j] = yy, 1.0
        fixed = self._lr_part(self.b2, xd, A)
        if self.rank > 0 and m.any():
            c, U = refit_rows(fixed, self.b2["V"], y, m, np.zeros_like(y), np.zeros_like(y), self.lam_c, self.lam_U,
                              np.zeros(len(twins), np.float32), np.zeros((len(twins), self.rank), np.float32))
        else:
            c, U = np.zeros(len(twins), np.float32), np.zeros((len(twins), self.rank), np.float32)
        z_lr = self._lr_part(self.lr, xd, A)
        for r, t in enumerate(twins):
            t.state = {"c": float(c[r]), "u": U[r].astype(np.float32), "n_memory": int(m[r].sum()),
                       "z_lr": z_lr[r], "z_b2": fixed[r] + c[r] + (U[r] @ self.b2["V"].T if self.rank else 0.0)}
            t.version += 1
            t.log.append({"event": "refresh", "version": t.version, "n_memory": int(m[r].sum()), "time": time.time()})


@dataclass
class PersonTwin:
    pid: int
    index: int                      # row of the person in the dataset
    demo_text: str
    x_demo: np.ndarray              # (D,) one-hot demographics
    memory: dict = field(default_factory=dict)      # item index -> {"value", "y", "wave", "order"}
    version: int = 0
    state: dict = field(default_factory=dict)
    log: list = field(default_factory=list)

    @staticmethod
    def from_data(data: SurveyData, p: int, items=()) -> "PersonTwin":
        t = PersonTwin(int(data.pids[p]), int(p), data.demo_text[p], data.X_demo[p].astype(np.float32))
        t.observe_many(data, list(items))
        return t

    # -- memory ---------------------------------------------------------------------------------------------
    def observe(self, j: int, value: float, item=None, y: float | None = None, wave: int | None = None) -> None:
        """Add (or overwrite) the person's answer to item j. Call `TwinPopulation.refresh` before the next query."""
        if y is None:
            if item is None:
                raise ValueError("observe needs the item (to binarise the raw answer) or y")
            y = item_target(item, value)
        self.memory[int(j)] = {"value": float(value), "y": float(y), "wave": None if wave is None else int(wave),
                               "order": len(self.memory)}
        self.log.append({"event": "observe", "item": int(j), "time": time.time()})

    def observe_many(self, data: SurveyData, items: list[int]) -> None:
        for j in items:
            w = None if data.wave is None else int(data.wave[self.index, j])
            self.observe(int(j), float(data.V[self.index, j]), y=float(data.Y[self.index, j]), wave=w)

    def forget(self, j: int) -> None:
        self.memory.pop(int(j), None)
        self.log.append({"event": "forget", "item": int(j), "time": time.time()})

    def memory_arrays(self) -> dict:
        return {j: (m["value"], m["y"]) for j, m in self.memory.items()}

    def xd(self, pop: TwinPopulation) -> np.ndarray:
        return (self.x_demo - pop.x_mean).astype(np.float32)

    # -- what the twin is given for one question --------------------------------------------------------------
    def retrieve(self, pop: TwinPopulation, j: int, k: int | None = None) -> list[int]:
        cand = np.array([i for i in self.memory if i != j], dtype=int)
        if cand.size == 0:
            return []
        order = np.argsort(-(pop.En[cand] @ pop.En[j]), kind="stable")[: (k or pop.top_k)]
        return [int(c) for c in cand[order]]

    def prompt(self, pop: TwinPopulation, j: int, k: int | None = None) -> str:
        item = pop.items[j]
        lines = [f"Respondent: {self.demo_text}",
                 f"Known answers of this respondent: {len(self.memory)}"]
        ev = self.retrieve(pop, j, k)
        if ev:
            lines.append("Their answers to related questions:")
            for i in ev:
                q = short_question_from_item(pop.items[i])
                lines.append(f"- {q} -> {pop.items[i].answer_label(self.memory[i]['value'])}")
        lines.append(f"Question: {short_question_from_item(item, 300)}")
        opts = "; ".join(o if len(o) <= 80 else o[:80] + "..." for o in item.options)
        lines.append(f"Options: {opts}")
        lines.append(f"Does this respondent answer: {' or '.join(item.positive_labels())[:200]}? Answer:")
        return "\n".join(lines)

    def signals(self, j: int) -> np.ndarray:
        if not self.state:
            raise RuntimeError("twin state is stale: call TwinPopulation.refresh([twin]) first")
        return np.array([self.state["z_lr"][j], self.state["z_b2"][j]], dtype=np.float32)

    def example(self, pop: TwinPopulation, j: int, y: float = float("nan")) -> dict:
        """Input of the LLM engine for item j (same layout as twin_ft episodes)."""
        v = pop.b2["V"][j] if pop.rank else np.zeros(0, np.float32)
        u = self.state["u"] if pop.rank else np.zeros(0, np.float32)
        return {"p": self.index, "j": int(j), "y": float(y), "text": self.prompt(pop, j),
                "u": np.asarray(u, np.float32), "v": np.asarray(v, np.float32), "s": self.signals(j)}

    # -- answers --------------------------------------------------------------------------------------------
    def ask(self, pop: TwinPopulation, items, engine=None) -> np.ndarray:
        """P(target answer) for each item: the LLM engine if given, else the statistical B2 signal."""
        items = [int(j) for j in items]
        if engine is not None:
            return engine.predict([self.example(pop, j) for j in items])
        z = np.array([self.state["z_b2"][j] for j in items], dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-z))

    def sample(self, pop: TwinPopulation, items, rng: np.random.Generator, engine=None, n: int = 1) -> np.ndarray:
        """n sampled answers (0/1) per item: the twin as a generative model of the person's responses."""
        p = self.ask(pop, items, engine)
        return (rng.random((n, len(p))) < p[None, :]).astype(np.int8)

    def answer_text(self, pop: TwinPopulation, j: int, prob: float) -> str:
        item = pop.items[j]
        pos = " or ".join(item.positive_labels())
        return f"{pos} (p = {prob:.2f})" if prob >= 0.5 else f"not {pos} (p = {1 - prob:.2f})"

    # -- persistence ----------------------------------------------------------------------------------------
    def to_dict(self, pop: TwinPopulation | None = None) -> dict:
        d = {"pid": self.pid, "index": self.index, "demo_text": self.demo_text, "x_demo": self.x_demo.tolist(),
             "version": self.version, "log": self.log[-50:],
             "memory": {(pop.item_ids[j] if pop else str(j)): m for j, m in self.memory.items()}}
        if self.state:
            d["state"] = {"c": self.state["c"], "u": np.asarray(self.state["u"]).tolist(),
                          "n_memory": self.state["n_memory"]}
        return d

    @staticmethod
    def from_dict(d: dict, pop: TwinPopulation | None = None) -> "PersonTwin":
        idx = {iid: j for j, iid in enumerate(pop.item_ids)} if pop else None
        t = PersonTwin(int(d["pid"]), int(d["index"]), d["demo_text"], np.asarray(d["x_demo"], np.float32),
                       version=int(d.get("version", 0)), log=list(d.get("log", [])))
        for key, m in d["memory"].items():
            t.memory[idx[key] if idx else int(key)] = dict(m)
        return t


def short_question_from_item(item, stem_chars: int = 110) -> str:
    stem = item.stem if len(item.stem) <= stem_chars else item.stem[:stem_chars].rsplit(" ", 1)[0] + "..."
    return f"{stem} {item.row}" if item.row else stem


def save_registry(path: Path, pop: TwinPopulation, twins: list[PersonTwin]) -> None:
    """Population (npz) + one JSON line per twin: enough to reload the twins and keep updating / querying them."""
    path.mkdir(parents=True, exist_ok=True)
    arr = {"En": pop.En, "x_mean": pop.x_mean, "feat_mu": pop.feat_mu, "feat_sd": pop.feat_sd,
           "item_mean": pop.item_mean, "b2_V": pop.b2["V"]}
    for name in ("lr", "b2"):
        for k in ("b", "W", "feat", "T"):
            if pop.__dict__[name][k] is not None:
                arr[f"{name}_{k}"] = pop.__dict__[name][k]
    np.savez_compressed(path / "population.npz", **arr)
    (path / "population.json").write_text(json.dumps({"item_ids": pop.item_ids, "lam_c": pop.lam_c,
                                                      "lam_U": pop.lam_U, "top_k": pop.top_k, "meta": pop.meta},
                                                     default=str), encoding="utf-8")
    with (path / "twins.jsonl").open("w", encoding="utf-8") as fh:
        for t in twins:
            fh.write(json.dumps(t.to_dict(pop), ensure_ascii=False, default=float) + "\n")


def load_registry(path: Path, data: SurveyData) -> tuple[TwinPopulation, list[PersonTwin]]:
    z = np.load(path / "population.npz")
    meta = json.loads((path / "population.json").read_text(encoding="utf-8"))

    def part(name, with_v):
        out = {k: (z[f"{name}_{k}"] if f"{name}_{k}" in z.files else None) for k in ("b", "W", "feat", "T")}
        if with_v:
            out["V"] = z["b2_V"]
        return out

    pop = TwinPopulation(list(data.items), meta["item_ids"], z["En"], z["x_mean"], z["feat_mu"], z["feat_sd"],
                         z["item_mean"], part("lr", False), part("b2", True), meta["lam_c"], meta["lam_U"],
                         meta["top_k"], meta.get("meta", {}))
    twins = [PersonTwin.from_dict(json.loads(line), pop)
             for line in (path / "twins.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pop.refresh(twins)
    return pop, twins
