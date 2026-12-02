"""Readout of Stage 2: the four arms, AUC per round, AUC per aspect, paired bootstrap.

Arms, all on the same directed pairs:
  A0  Stage 1 a0 (pre-date profiles only)
  A1  logistic regression on logit a0 + the history input (the chooser's ratings on earlier dates tonight, the
      partner's self-ratings, the chooser's importance weights); cross-fitted: leave-one-wave-out with >= 3
      waves, else 5 folds grouped by chooser, so it never sees the labels of the rows it scores
  A2  the twin's P(dec) before talking (same input as A3, no conversation)
  A3  Stage 2: the twin's affinity a_T after the last round (6 rounds ~ the 4-minute date)
A0, A2, A3 are read off directly, nothing is fitted. Per round t = 0..T the AUC of a_t against dec says which
round is best; per aspect, the AUC of the computed score s_a,t against "the rating the chooser gave this
partner is above the chooser's own mean rating on that aspect".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from twinconv.engine import logit
from twinconv.history import ASPECTS, RATINGS, SELF

HISTORY_COLS = ([f"h_mean_{k}" for k in RATINGS] + ["h_n"] + [f"pself_{a}" for a in SELF]
                + [f"w_{a}" for a in ASPECTS])


def folds(df: pd.DataFrame) -> tuple[np.ndarray, str]:
    if df["wave"].nunique() >= 3:
        return df["wave"].to_numpy(), "leave-one-wave-out"
    return df["chooser"].to_numpy(), "5-fold grouped by chooser"


def crossfit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float = 1.0) -> np.ndarray:
    out = np.full(len(y), np.nan)
    ug = np.unique(groups)
    if len(ug) <= 25:                                   # waves: leave one group out
        splitter = [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in ug]
    else:                                               # persons: 5 grouped folds
        splitter = list(GroupKFold(n_splits=5).split(X, y, groups))
    for tr, te in splitter:
        if len(np.unique(y[tr])) < 2:
            out[te] = y[tr].mean()
            continue
        m = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=C, max_iter=2000))
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return np.where(np.isnan(out), y.mean(), out)


def arm_scores(df: pd.DataFrame, T: int) -> tuple[dict[str, np.ndarray], str]:
    y = df["y"].to_numpy()
    g, scheme = folds(df)
    X = np.column_stack([logit(df["a0"]), df[HISTORY_COLS].to_numpy(float)])
    return {"A0": df["a0"].to_numpy(), "A1": crossfit(X, y, g, C=0.1), "A2": df["dec_t0"].to_numpy(),
            "A3": df[f"a_t{T}"].to_numpy()}, scheme


def _auc(y, s) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if ok.sum() > 1 and len(np.unique(y[ok])) == 2 else float("nan")


def round_table(df: pd.DataFrame, T: int, B: int = 500, seed: int = 0) -> pd.DataFrame:
    """AUC of the affinity a_t against dec after every round, with a bootstrap CI over choosers."""
    y, ch = df["y"].to_numpy(float), df["chooser"].to_numpy()
    rng = np.random.default_rng(seed)
    people = np.unique(ch)
    idx_of = {c: np.where(ch == c)[0] for c in people}
    boots = [np.concatenate([idx_of[c] for c in rng.choice(people, len(people))]) for _ in range(B)]
    rows = []
    for t in range(T + 1):
        a = np.clip(df[f"a_t{t}"].to_numpy(float), 1e-4, 1 - 1e-4)
        bs = [v for v in (_auc(y[ix], a[ix]) for ix in boots) if np.isfinite(v)]
        rows.append({"round": t, "AUC": _auc(y, a), "AUC_lo": np.percentile(bs, 2.5) if bs else np.nan,
                     "AUC_hi": np.percentile(bs, 97.5) if bs else np.nan, "within_AUC": within_auc(y, a, ch),
                     "logloss": log_loss(y, a, labels=[0, 1]), "twin_P(dec)_AUC": _auc(y, df[f"dec_t{t}"].to_numpy())})
    return pd.DataFrame(rows)


def aspect_table(df: pd.DataFrame, T: int) -> pd.DataFrame:
    """AUC of each computed aspect score against the true aspect rating (above the chooser's own mean)."""
    rows = []
    for a in ASPECTS:
        lab = df[f"lab_{a}"].to_numpy(float)
        r = {"aspect": a, "n": int(np.isfinite(lab).sum())}
        for t in range(T + 1):
            r[f"t{t}"] = _auc(lab, df[f"s_{a}_t{t}"].to_numpy(float))
        rows.append(r)
    return pd.DataFrame(rows)


def within_auc(y, p, chooser) -> float:
    vals = []
    for c in np.unique(chooser):
        m = chooser == c
        if len(np.unique(y[m])) == 2:
            vals.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(vals)) if vals else float("nan")


def match_auc(df: pd.DataFrame, p: np.ndarray) -> float:
    d = df.assign(p=p)
    back = d.set_index(["chooser", "chosen"])["p"]
    rows = []
    for r in d.itertuples(index=False):
        if r.chooser < r.chosen and (r.chosen, r.chooser) in back.index:
            rows.append((r.match, r.p * back[(r.chosen, r.chooser)]))
    if len(rows) < 2 or len({m for m, _ in rows}) < 2:
        return float("nan")
    m, s = zip(*rows)
    return float(roc_auc_score(m, s))


def metrics(df: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    y, ch = df["y"].to_numpy(), df["chooser"].to_numpy()
    rows = []
    for name, p in scores.items():
        pc = np.clip(p, 1e-4, 1 - 1e-4)
        rows.append({"arm": name, "AUC": roc_auc_score(y, pc) if len(np.unique(y)) == 2 else np.nan,
                     "within_AUC": within_auc(y, pc, ch), "logloss": log_loss(y, pc, labels=[0, 1]),
                     "Brier": brier_score_loss(y, pc), "match_AUC": match_auc(df, pc)})
    return pd.DataFrame(rows)


def paired_bootstrap(df: pd.DataFrame, scores: dict[str, np.ndarray], pairs: list[tuple[str, str]],
                     B: int = 500, seed: int = 0) -> pd.DataFrame:
    """Difference (first - second) in AUC and log-loss, bootstrap over choosers (persons)."""
    rng = np.random.default_rng(seed)
    y, ch = df["y"].to_numpy(), df["chooser"].to_numpy()
    people = np.unique(ch)
    idx_of = {c: np.where(ch == c)[0] for c in people}
    rows = []
    for a, b in pairs:
        pa, pb = np.clip(scores[a], 1e-4, 1 - 1e-4), np.clip(scores[b], 1e-4, 1 - 1e-4)
        dA, dL = [], []
        for _ in range(B):
            ix = np.concatenate([idx_of[c] for c in rng.choice(people, len(people))])
            if len(np.unique(y[ix])) < 2:
                continue
            dA.append(roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]))
            dL.append(log_loss(y[ix], pa[ix], labels=[0, 1]) - log_loss(y[ix], pb[ix], labels=[0, 1]))
        full_A = roc_auc_score(y, pa) - roc_auc_score(y, pb) if len(np.unique(y)) == 2 else np.nan
        full_L = log_loss(y, pa, labels=[0, 1]) - log_loss(y, pb, labels=[0, 1])
        rows.append({"contrast": f"{a} - {b}", "dAUC": full_A,
                     "dAUC_lo": np.percentile(dA, 2.5) if dA else np.nan,
                     "dAUC_hi": np.percentile(dA, 97.5) if dA else np.nan,
                     "dLogloss": full_L, "dLogloss_lo": np.percentile(dL, 2.5) if dL else np.nan,
                     "dLogloss_hi": np.percentile(dL, 97.5) if dL else np.nan})
    return pd.DataFrame(rows)


CONTRASTS = [("A3", "A0"), ("A3", "A1"), ("A3", "A2")]
