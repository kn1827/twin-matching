"""Twin study: build one twin per panel person, train the LLM engine once, measure fidelity as memory grows.

Protocol (Toubia et al. 2025 for Twin-2K-500; the same shape on GSS and MovieLens):
1. Panel: `n_panel` persons. Twin-2K: their held-out items are the questions repeated in wave 4 (the
   test-retest ceiling exists exactly there); the truth is their wave 1-3 answer, the retest answer is kept
   for the ceiling only. Other datasets: a random `holdout_frac` of each panel person's answers.
2. Episode persons: half of the other persons; a random `target_frac` of their answers are training targets.
3. Population fit (frozen item side): LR and B2 = LR + MF on every observed cell except the panel's held-out
   cells and the episode targets, with the hyper-parameters learned on R1 (tuning.py).
4. Training episodes: each episode person gets a twin whose memory is a random subset of its non-target
   answers, of a size drawn from `k_grid` (DropoutNet-style: the engine learns to answer with any amount of
   memory); its targets are the labels. The LLM engine is fine-tuned once (twin_ft.train_twin, subprocess).
5. Update curve: every panel twin starts with an empty memory (k = 0, demographics only), is queried on all its
   held-out items, then OBSERVES more of its own answers (nested, in a fixed random order) and is queried again
   at each k of `k_grid` up to its full memory. Only `PersonTwin.observe` + `TwinPopulation.refresh` run
   between two k: no model is refitted (update without retraining).
6. Fidelity (twin_fidelity.evaluate) for B0, LR, B2 and the twin; registry of the panel twins saved
   (population + one JSON per twin + the fine-tuned engine) so they can be reloaded, updated and queried.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lrmf_twin.data.twin2k import SurveyData
from lrmf_twin.features import answer_features, centred_demographics
from lrmf_twin.twin_fidelity import evaluate
from lrmf_twin.twin_person import PersonTwin, TwinPopulation, save_registry
from lrmf_twin.tuning import fit_b2, fit_lr

ALL = -1          # k = all memory


@dataclass
class TwinStudyConfig:
    n_panel: int = 100
    holdout_frac: float = 0.25
    max_holdout: int = 120
    min_answers: int = 30
    target_frac: float = 0.25
    episode_frac: float = 0.5
    k_grid: tuple = (0, 10, 50, ALL)
    top_k: int = 8
    bootstrap: int = 500
    seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def _panel(data: SurveyData, Y4, cfg: TwinStudyConfig, rng) -> tuple[np.ndarray, np.ndarray]:
    obs = ~np.isnan(data.Y)
    hold = np.zeros_like(obs)
    if Y4 is not None:
        retest_items = (~np.isnan(Y4)).any(0)
        cand_hold = obs & retest_items[None, :]
        ok = (cand_hold.sum(1) >= 10) & ((obs & ~cand_hold).sum(1) >= cfg.min_answers)
        if ok.sum() < 5:                   # too few repeated questions (e.g. an item subset): random hold-out
            return _panel(data, None, cfg, rng)
        persons = rng.choice(np.flatnonzero(ok), min(cfg.n_panel, int(ok.sum())), replace=False)
        hold[persons] = cand_hold[persons]
    else:
        ok = obs.sum(1) >= cfg.min_answers
        persons = rng.choice(np.flatnonzero(ok), min(cfg.n_panel, int(ok.sum())), replace=False)
        for p in persons:
            items = np.flatnonzero(obs[p])
            n = min(cfg.max_holdout, max(5, int(round(cfg.holdout_frac * items.size))))
            hold[p, rng.choice(items, n, replace=False)] = True
    return np.sort(persons), hold


def _memory_order(obs_row: np.ndarray, rng) -> np.ndarray:
    return rng.permutation(np.flatnonzero(obs_row))


def _k_value(k: int, n: int) -> int:
    return n if k == ALL else min(k, n)


def build_study(data: SurveyData, E: np.ndarray, tuned: dict, base_cfg, cfg: TwinStudyConfig, n_examples: int,
                Y4: np.ndarray | None = None, log=print) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(cfg.seed + 907)
    obs = ~np.isnan(data.Y)
    panel, hold = _panel(data, Y4, cfg, rng)
    others = np.setdiff1d(np.arange(data.shape[0]), panel)
    ep_persons = np.sort(rng.choice(others, max(1, int(round(cfg.episode_frac * others.size))), replace=False))
    target = np.zeros_like(obs)
    for p in ep_persons:
        items = np.flatnonzero(obs[p])
        n = max(1, int(round(cfg.target_frac * items.size)))
        target[p, rng.choice(items, n, replace=False)] = True
    train = obs & ~hold & ~target

    Xd = centred_demographics(data.X_demo)
    A = answer_features(data, train)
    lr = fit_lr(data.Y, train, Xd, A, tuned["lr_C"], base_cfg)
    lr_comp = lr.components()
    b2 = fit_b2(data.Y, train, Xd, A, tuned["lr_C"], tuned.get("mf"), base_cfg, lr)
    b2_comp = b2.components()
    lam = (tuned.get("mf") or {}).get("lam", base_cfg.lam_U)
    if b2 is not lr:
        b2.release()
    lr.release()
    pop = TwinPopulation.from_fits(data, train, lr_comp, b2_comp, E, lam_c=lam, lam_U=lam, top_k=cfg.top_k,
                                   meta={"dataset": data.name, "lr_C": tuned["lr_C"], "mf": tuned.get("mf"),
                                         "population_cells": int(train.sum())})
    log(f"    twin study: panel {panel.size} persons ({int(hold.sum())} held-out cells"
        f"{', wave-4 retest items' if Y4 is not None else ''}), {ep_persons.size} episode persons, population fit "
        f"on {int(train.sum())} cells (rank {pop.rank}), {time.time() - t0:.0f}s")

    # -- training episodes: twins with a random memory size, targets = hidden answers ---------------------------
    grid = [k for k in cfg.k_grid]
    twins, tcells = [], []
    for p in ep_persons:
        mem = _memory_order(obs[p] & ~target[p], rng)
        k = _k_value(int(rng.choice(grid)), mem.size)
        twins.append(PersonTwin.from_data(data, int(p), mem[:k]))
        tcells.append(np.flatnonzero(target[p]))
    pop.refresh(twins)
    pairs = [(i, j) for i, js in enumerate(tcells) for j in js]
    if len(pairs) > n_examples:
        pairs = [pairs[i] for i in rng.choice(len(pairs), n_examples, replace=False)]
    val_twins = set(rng.choice(len(twins), max(1, len(twins) // 10), replace=False).tolist())
    train_ex, val_ex = [], []
    for i, j in pairs:
        ex = twins[i].example(pop, int(j), float(data.Y[twins[i].index, j]))
        (val_ex if i in val_twins else train_ex).append(ex)

    # -- update curve on the panel: observe -> refresh -> query, no refit ------------------------------------------
    panel_twins = [PersonTwin.from_data(data, int(p)) for p in panel]
    orders = [_memory_order(obs[p] & ~hold[p], rng) for p in panel]
    evals, meta_rows = {}, {}
    for k in sorted(grid, key=lambda k: (k == ALL, k)):
        for t, order in zip(panel_twins, orders):
            want = _k_value(k, order.size)
            t.observe_many(data, [int(j) for j in order[len(t.memory):want]])
        pop.refresh(panel_twins)
        exs, rows = [], []
        for t in panel_twins:
            for j in np.flatnonzero(hold[t.index]):
                ex = t.example(pop, int(j), float(data.Y[t.index, j]))
                exs.append(ex)
                z = ex["s"]
                rows.append({"k": int(k), "p": t.index, "pid": t.pid, "j": int(j), "item_id": pop.item_ids[j],
                             "n_memory": len(t.memory), "y": float(data.Y[t.index, j]),
                             "y_retest": float(Y4[t.index, j]) if Y4 is not None else np.nan,
                             "B0": float(pop.item_mean[j]), "LR": float(1 / (1 + np.exp(-z[0]))),
                             "B2": float(1 / (1 + np.exp(-z[1])))})
        evals[int(k)], meta_rows[int(k)] = exs, rows
    log(f"    twin study: {len(train_ex)} training / {len(val_ex)} validation episodes, update curve k = "
        f"{[int(k) for k in sorted(grid, key=lambda k: (k == ALL, k))]} x {len(meta_rows[ALL])} panel cells")
    return {"pop": pop, "panel_twins": panel_twins, "train": train_ex, "val": val_ex, "eval": evals,
            "rows": meta_rows, "rank": pop.rank, "Y4": Y4, "panel": panel}


def run_twin_study(data: SurveyData, E: np.ndarray, tuned: dict, base_cfg, ftc, cfg: TwinStudyConfig,
                   Y4: np.ndarray | None, out_dir: Path, log=print, workdir: Path | None = None) -> dict:
    """Full study; ftc=None evaluates the statistical engines only (no LLM twin)."""
    from lrmf_twin.twin_ft import train_in_subprocess, train_twin
    n_ex = (ftc.n_train + ftc.n_val) if ftc is not None else 0
    st = build_study(data, E, tuned, base_cfg, cfg, n_ex, Y4, log)
    engines = ["B0", "LR", "B2"]
    fit_info = None
    reg_dir = out_dir / "twins"
    if ftc is not None and st["train"]:
        episodes = {"train": st["train"], "val": st["val"], "eval": st["eval"], "rank": st["rank"],
                    "save_path": str(reg_dir / "engine.pt")}
        fit = train_twin(episodes, ftc, log) if workdir is None else train_in_subprocess(episodes, ftc, workdir, log)
        if fit is not None:
            engines.append("twin")
            for k, z in fit["z_eval"].items():
                for row, zz in zip(st["rows"][k], z):
                    row["twin"] = float(1 / (1 + np.exp(-zz)))
            fit_info = {k: v for k, v in fit.items() if k != "z_eval"}
            log(f"    twin study engine: best step {fit['best_step']} ({fit['stop']}), validation log-loss "
                f"{fit['val_logloss_at_lr']:.4f} (step 0 = LR) -> {fit['best_val_logloss']:.4f}")
    rows = [r for k in st["rows"] for r in st["rows"][k]]
    fid = evaluate(rows, data, engines, B=cfg.bootstrap, seed=cfg.seed)
    save_registry(reg_dir, st["pop"], st["panel_twins"])
    return {"config": cfg.as_dict(), "fidelity": fid, "rows": rows, "fit": fit_info, "engines": engines,
            "panel": st["panel"].tolist(), "registry": str(reg_dir), "retest": Y4 is not None}
