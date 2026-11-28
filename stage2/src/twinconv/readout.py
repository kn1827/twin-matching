"""Readout and evaluation arms: from date sessions to P(dec), P(match), metrics and paired bootstrap.

Arms (per twin design), all cross-fitted (leave-one-wave-out with >= 3 waves, else 5 folds grouped by
chooser), so no arm sees the labels of the rows it scores:
  A0   Stage 1 a0 as is
  A1   pair profile model: logistic regression on both people's pre-date profiles + logit a0
  A2a  twin, no conversation, partner's public items only          (logit a0 + twin's dec, like)
  A2b  twin, no conversation, partner's whole disclosable profile  (logit a0 + twin's dec, like)
  A3   conversation                                               (logit a0 + logit a_T + final dec, like)
  A4   placebo: A3's conversation features shuffled across pairs of the same wave
  A3+A1  A1's score plus A3's features
Hypotheses: H1 A3 > A2a; H2 A3 >= A2b; H3 A3+A1 > A1 (and A3 > A1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from twinconv.engine import logit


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
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return np.where(np.isnan(out), y.mean(), out)


def profile_matrix(df: pd.DataFrame, rich: pd.DataFrame) -> np.ndarray:
    num = rich.select_dtypes("number")
    num = num.fillna(num.mean())
    A = num.iloc[df["chooser"].to_numpy()].to_numpy()
    B = num.iloc[df["chosen"].to_numpy()].to_numpy()
    return np.column_stack([A, B, np.abs(A - B), logit(df["a0"])])


def arm_scores(df: pd.DataFrame, rich: pd.DataFrame, seed: int = 0) -> tuple[dict[str, np.ndarray], str]:
    y = df["y"].to_numpy()
    g, scheme = folds(df)
    la0 = logit(df["a0"])
    s = {"A0": df["a0"].to_numpy()}
    s["A1"] = crossfit(profile_matrix(df, rich), y, g, C=0.1)
    s["A2a"] = crossfit(np.column_stack([la0, logit(df["a2a_dec"]), df["a2a_like"]]), y, g)
    s["A2b"] = crossfit(np.column_stack([la0, logit(df["a2b_dec"]), df["a2b_like"]]), y, g)
    conv = np.column_stack([logit(df["aT"]), logit(df["dec_T"]), df["like_T"]])
    s["A3"] = crossfit(np.column_stack([la0, conv]), y, g)
    rng = np.random.default_rng(seed)
    perm = np.arange(len(df))
    for w in df["wave"].unique():
        ix = np.where(df["wave"].to_numpy() == w)[0]
        perm[ix] = rng.permutation(ix)
    s["A4"] = crossfit(np.column_stack([la0, conv[perm]]), y, g)
    s["A3+A1"] = crossfit(np.column_stack([logit(s["A1"]), la0, conv]), y, g)
    return s, scheme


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


CONTRASTS = [("A3", "A2a"), ("A3", "A2b"), ("A3", "A1"), ("A3+A1", "A1"), ("A3", "A4"), ("A3", "A0")]
