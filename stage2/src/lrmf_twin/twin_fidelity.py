"""Fidelity of digital twins: is the twin a model of THIS person, and does a sample of twins behave like people?

Input: one row per (memory size k, panel person p, held-out item j) with the person's true answer y (waves 1-3
for Twin-2K), the wave-4 retest answer when the dataset has one, and each engine's P(y = 1). Engines: B0 (item
mean), LR, B2 (LR + MF), twin (fine-tuned LLM). The twin's deterministic answer is 1{p > 0.5} (temperature 0,
as in Toubia et al. 2025); its sampled answer is Bernoulli(p).

Individual level
* accuracy = share of held-out answers the twin reproduces (Toubia et al. 2025, binary items);
  expected accuracy of the sampled twin = mean(p y + (1 - p)(1 - y)); log-loss; per-person AUC.
* test-retest ceiling (Twin-2K): human retest accuracy = share of the same person-items answered the same way
  two weeks later. Normalised accuracy = twin accuracy / retest accuracy on the same cells, as a ratio of the
  averages (Toubia et al. 2025, "relative accuracy") and as the mean of per-person ratios (Park et al. 2024).
* update curve: every metric at each memory size k (k = 0: demographics-only twin).
Individuation (Peng et al. 2025, "insufficient individuation", "stereotyping")
* between-person correlation of p and y per item, averaged on the Fisher-z scale;
* dispersion ratio SD_twin / SD_human of the deterministic answers per item (< 1 = compressed variance);
* stereotyping: MAD between the twin with full memory and the demographics-only twin (k = 0), and the gain
  in accuracy from k = 0 to full memory.
Sample-level distortions (Park et al. 2024 v4: biased averages, compressed variance, over-correlated items,
collapse onto one dimension; Peng et al. 2025: hyper-rationality), on sampled answers of the panel
* |mean twin answer - mean human answer| per item; correlation of the inter-item correlation matrices; mean |r|
  ratio (over-correlation); share of variance on the first principal component, twin vs human; normative-answer
  rate on items scored as correct / incorrect (nominal items), twin minus human.
Representation bias (Park et al. 2024; Peng et al. 2025): accuracy gap (max - min) across the groups of each
demographic variable (groups with >= `min_group` panel persons), averaged over variables.
Statistical substitutability (Wang et al. 2026): per-item rho = Corr(y, p) on the panel; the variance-reduction
ceiling of a prediction-powered estimator is rho^2 (mean over items) and the human-sample equivalence factor
is 1 / (1 - rho^2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lrmf_twin.metrics import auc


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _fisher_mean(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    return float(np.tanh(np.mean(np.arctanh(np.clip(r, -0.999, 0.999))))) if r.size else float("nan")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def person_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per-person accuracy, expected accuracy, log-loss, AUC and retest accuracy of engine `col`."""
    d = df.assign(hit=((df[col] > 0.5).astype(float) == df["y"]).astype(float),
                  hit_exp=df[col] * df["y"] + (1 - df[col]) * (1 - df["y"]),
                  ll=_ll(df["y"].to_numpy(), df[col].to_numpy()))
    has_rt = d["y_retest"].notna()
    d["rt_hit"] = np.where(has_rt, (d["y_retest"] == d["y"]).astype(float), np.nan)
    d["hit_rt_cells"] = np.where(has_rt, d["hit"], np.nan)
    g = d.groupby("p")
    out = pd.DataFrame({"cells": g.size(), "acc": g["hit"].mean(), "acc_exp": g["hit_exp"].mean(),
                        "logloss": g["ll"].mean(), "retest_acc": g["rt_hit"].mean(),
                        "acc_on_retest_cells": g["hit_rt_cells"].mean()})
    out["auc"] = g.apply(lambda x: auc(x["y"].to_numpy(), x[col].to_numpy())
                         if x["y"].nunique() == 2 else np.nan, include_groups=False)
    return out


def individual(df: pd.DataFrame, col: str, B: int = 0, seed: int = 0) -> dict:
    pt = person_table(df, col)
    res = {"persons": int(len(pt)), "cells": int(pt["cells"].sum()), "accuracy": float(pt["acc"].mean()),
           "expected_accuracy": float(pt["acc_exp"].mean()), "logloss": float(pt["logloss"].mean()),
           "person_auc": float(pt["auc"].mean()), "accuracy_sd_across_persons": float(pt["acc"].std())}
    rt = pt.dropna(subset=["retest_acc"])
    if len(rt):
        res["retest_accuracy"] = float(rt["retest_acc"].mean())
        res["accuracy_on_retest_cells"] = float(rt["acc_on_retest_cells"].mean())
        res["normalized_accuracy"] = res["accuracy_on_retest_cells"] / res["retest_accuracy"]
        ratio = rt["acc_on_retest_cells"] / rt["retest_acc"].replace(0, np.nan)
        res["normalized_accuracy_person_mean"] = float(ratio.mean())
        if B:
            rng = np.random.default_rng(seed)
            a, r = rt["acc_on_retest_cells"].to_numpy(), rt["retest_acc"].to_numpy()
            idx = rng.integers(0, len(rt), (B, len(rt)))
            boots = a[idx].mean(1) / r[idx].mean(1)
            res["normalized_accuracy_ci"] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    return res


def individuation(df: pd.DataFrame, col: str, min_persons: int = 10) -> dict:
    rs, ratios = [], []
    for _, x in df.groupby("j"):
        if len(x) < min_persons:
            continue
        rs.append(_corr(x[col].to_numpy(), x["y"].to_numpy()))
        sd_h = np.std(x["y"].to_numpy())
        if sd_h > 1e-9:
            ratios.append(np.std((x[col] > 0.5).astype(float).to_numpy()) / sd_h)
    ratios = np.array(ratios)
    rs = np.array(rs)
    return {"items": int(len(rs)), "between_person_r": _fisher_mean(rs),
            "rho2_mean": float(np.nanmean(rs ** 2)) if np.isfinite(rs).any() else float("nan"),
            "dispersion_ratio_median": float(np.median(ratios)) if ratios.size else float("nan"),
            "share_items_compressed": float(np.mean(ratios < 1)) if ratios.size else float("nan")}


def _corr_matrix(M: np.ndarray, min_pairs: int) -> np.ndarray:
    J = M.shape[1]
    R = np.full((J, J), np.nan)
    ok = ~np.isnan(M)
    for a in range(J):
        for b in range(a + 1, J):
            both = ok[:, a] & ok[:, b]
            if both.sum() >= min_pairs:
                R[a, b] = _corr(M[both, a], M[both, b])
    return R


def _pc1_share(M: np.ndarray) -> float:
    X = np.where(np.isnan(M), np.nanmean(M, 0, keepdims=True), M)
    X = X[:, np.std(X, 0) > 1e-9]
    if X.shape[1] < 2:
        return float("nan")
    X = (X - X.mean(0)) / X.std(0)
    ev = np.linalg.eigvalsh(np.cov(X, rowvar=False))
    return float(ev[-1] / ev.sum())


def distortions(df: pd.DataFrame, col: str, normative_items: set, seed: int = 0, min_pairs: int = 20,
                max_items: int = 150) -> dict:
    """Sample-level distortions of a panel of twins answering by sampling (Bernoulli p) vs the humans."""
    rng = np.random.default_rng(seed)
    d = df.assign(s=(rng.random(len(df)) < df[col]).astype(float))
    by_item = d.groupby("j").agg(h=("y", "mean"), t=("s", "mean"), n=("y", "size"))
    by_item = by_item[by_item["n"] >= min_pairs]
    res = {"mean_abs_item_bias": float((by_item["t"] - by_item["h"]).abs().mean()) if len(by_item) else np.nan}
    items = by_item.sort_values("n", ascending=False).index[:max_items]
    if len(items) >= 3:
        persons = np.sort(d["p"].unique())
        pi = {p: i for i, p in enumerate(persons)}
        ji = {j: i for i, j in enumerate(items)}
        H = np.full((len(persons), len(items)), np.nan)
        T = H.copy()
        sub = d[d["j"].isin(ji)]
        rr, cc = sub["p"].map(pi).to_numpy(), sub["j"].map(ji).to_numpy()
        H[rr, cc], T[rr, cc] = sub["y"].to_numpy(), sub["s"].to_numpy()
        RH, RT = _corr_matrix(H, min_pairs), _corr_matrix(T, min_pairs)
        ok = np.isfinite(RH) & np.isfinite(RT)
        if ok.sum() >= 3:
            res["corr_matrix_fidelity"] = _corr(RH[ok], RT[ok])
            res["over_correlation_ratio"] = float(np.mean(np.abs(RT[ok])) / max(np.mean(np.abs(RH[ok])), 1e-9))
        res["pc1_share_human"], res["pc1_share_twin"] = _pc1_share(H), _pc1_share(T)
    norm = d[d["j"].isin(normative_items)]
    if len(norm):
        res["normative_rate_gap"] = float(norm["s"].mean() - norm["y"].mean())
    return res


def representation_bias(df: pd.DataFrame, col: str, groups: dict, min_group: int = 10) -> dict:
    """groups: variable -> {person index -> group label}. Accuracy gap across groups, per variable."""
    pt = person_table(df, col)
    gaps = {}
    for var, lab in groups.items():
        g = pt.assign(g=pt.index.map(lab)).dropna(subset=["g"]).groupby("g")["acc"].agg(["mean", "size"])
        g = g[g["size"] >= min_group]
        if len(g) >= 2:
            gaps[var] = float(g["mean"].max() - g["mean"].min())
    return {"mean_gap": float(np.mean(list(gaps.values()))) if gaps else float("nan"), "by_variable": gaps}


def self_consistency(df: pd.DataFrame, col: str) -> dict:
    """Agreement of two independent samples of the twin (its own test-retest) vs the human retest."""
    p = df[col].to_numpy()
    res = {"twin_sample_retest": float(np.mean(p ** 2 + (1 - p) ** 2))}
    rt = df["y_retest"].notna()
    if rt.any():
        res["human_retest"] = float((df.loc[rt, "y_retest"] == df.loc[rt, "y"]).mean())
    return res


def demographic_groups(data, persons) -> dict:
    """variable -> {person: group} from one-hot demographic names `variable=value`."""
    out: dict = {}
    names = data.demo_names
    for p in persons:
        for k in np.flatnonzero(data.X_demo[p] > 0.5):
            var, _, val = names[k].partition("=")
            out.setdefault(var, {})[int(p)] = val
    return out


def evaluate(rows: list[dict], data, engines: list[str], B: int = 500, seed: int = 0) -> dict:
    df = pd.DataFrame(rows)
    ks = sorted(df["k"].unique(), key=lambda k: (k < 0, k))      # k = -1 (all memory) last
    k_all = ks[-1]
    normative = {j for j, it in enumerate(data.items) if it.kind == "nominal"}
    groups = demographic_groups(data, df["p"].unique())
    out = {"k_grid": [int(k) for k in ks], "engines": engines, "by_k": {}, "at_full_memory": {}}
    for k in ks:
        dk = df[df["k"] == k]
        out["by_k"][int(k)] = {e: {**individual(dk, e, B if k == k_all else 0, seed), **individuation(dk, e)}
                               for e in engines}
    full = df[df["k"] == k_all]
    for e in engines:
        out["at_full_memory"][e] = {"distortions": distortions(full, e, normative, seed),
                                    "representation_bias": representation_bias(full, e, groups),
                                    "self_consistency": self_consistency(full, e)}
    k0 = df[df["k"] == ks[0]]
    if ks[0] != k_all:
        key = ["p", "j"]
        m = full.merge(k0, on=key, suffixes=("", "_k0"))
        out["stereotyping"] = {e: {"mad_full_vs_demographics_only": float((m[e] - m[f"{e}_k0"]).abs().mean()),
                                   "accuracy_gain_from_memory": out["by_k"][int(k_all)][e]["accuracy"]
                                   - out["by_k"][int(ks[0])][e]["accuracy"]} for e in engines}
    if "twin" in engines and "LR" in engines and B:
        pt_t, pt_l = person_table(full, "twin"), person_table(full, "LR")
        diff = (pt_t["acc"] - pt_l["acc"]).to_numpy()
        rng = np.random.default_rng(seed + 1)
        boots = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
        out["twin_minus_LR_accuracy"] = {"mean": float(diff.mean()),
                                         "ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}
    return out
