"""Readout of Stage 2: the decision algorithm, the arms, AUC per round and per aspect, paired bootstrap.

The twin decides nothing. P(dec) comes from one weight algorithm, fitted for each held-out wave on the REAL
dates of the other waves (all 21 waves of Columbia, not only the simulated ones), so it never sees a label of
the wave it scores:
  base     logit a0 + the history input (the chooser's ratings on earlier dates tonight, the partner's
           self-ratings, the chooser's importance weights w_a)
  aspects  z_a = (rating of aspect a - habit mean) / habit SD on the chooser's own scale (history.habit), and
           w_a * z_a (the chooser's stated importance of that aspect)
In training z_a is the rating the person really gave; at test time it is the twin's rating after round t.
Arms, all on the same directed pairs:
  A0       Stage 1 a0 (pre-date profiles only)
  A1       the algorithm without aspects (base only)
  A2       the algorithm with the twin's aspects before a word is said (round 0)
  A3       the algorithm with the twin's aspects after the last round (6 rounds ~ the 4-minute date)
  ceiling  the algorithm with the aspects the person really gave (what a perfect perceiver would reach)
Per round t = 0..T, the AUC of A3 at round t says which round is best; per aspect, the AUC of the twin's
rating against "the rating the chooser gave this partner is above the chooser's own mean on that aspect".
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
from twinconv.history import ASPECTS, RATINGS, SELF, habit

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


def _model(C: float = 0.1):
    return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000))


def _base(d: pd.DataFrame) -> np.ndarray:
    return np.column_stack([logit(d["a0"]), d[HISTORY_COLS].to_numpy(float)])


def _aspects(d: pd.DataFrame, x: np.ndarray, pop: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """z_a on the chooser's own scale and w_a * z_a (x: rows x 6 ratings, nan = missing)."""
    mu, sd = habit(d, *pop)
    z = (x - mu) / sd
    w = d[[f"w_{a}" for a in ASPECTS]].to_numpy(float)
    return np.column_stack([z, np.where(np.isfinite(w), w, 1 / 6) * z])


def decision_scores(real: pd.DataFrame, sim: pd.DataFrame, T: int) -> tuple[pd.DataFrame, str]:
    """P(dec) of every arm for the simulated pairs `sim` (needs a0, HISTORY_COLS, h_* habit columns, w_*,
    r_<aspect> for the ceiling and s_<aspect>_t<t> from the twins). `real`: every directed pair (attach)."""
    R = [f"r_{a}" for a in ASPECTS]
    out = pd.DataFrame(index=sim.index, columns=["p_A0", "p_A1", *(f"p_A3_t{t}" for t in range(T + 1)), "p_ceiling"],
                       dtype=float)
    out["p_A0"] = sim["a0"].to_numpy(float)
    for w, te in sim.groupby("wave"):
        tr = real[real["wave"] != w]
        y = tr["y"].to_numpy()
        pop = (np.nanmean(tr[R].to_numpy(float), 0), np.nanstd(tr[R].to_numpy(float), 0))
        base = _model().fit(_base(tr), y)
        full = _model().fit(np.column_stack([_base(tr), _aspects(tr, tr[R].to_numpy(float), pop)]), y)
        out.loc[te.index, "p_A1"] = base.predict_proba(_base(te))[:, 1]
        for t in range(T + 1):
            x = te[[f"s_{a}_t{t}" for a in ASPECTS]].to_numpy(float)
            out.loc[te.index, f"p_A3_t{t}"] = full.predict_proba(np.column_stack([_base(te), _aspects(te, x, pop)]))[:, 1]
        out.loc[te.index, "p_ceiling"] = full.predict_proba(
            np.column_stack([_base(te), _aspects(te, te[R].to_numpy(float), pop)]))[:, 1]
    out["p_A2"], out["p_A3"] = out["p_A3_t0"], out[f"p_A3_t{T}"]
    return out, "fitted per held-out wave on the real dates of the other waves"


def arms(p: pd.DataFrame) -> dict[str, np.ndarray]:
    return {k: p[f"p_{k}"].to_numpy(float) for k in ("A0", "A1", "A2", "A3", "ceiling")}


def _auc(y, s) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if ok.sum() > 1 and len(np.unique(y[ok])) == 2 else float("nan")


def round_table(df: pd.DataFrame, T: int, B: int = 500, seed: int = 0) -> pd.DataFrame:
    """AUC of the algorithm's P(dec) with the twin's aspects after round t (p_A3_t<t>), bootstrap CI over choosers."""
    y, ch = df["y"].to_numpy(float), df["chooser"].to_numpy()
    rng = np.random.default_rng(seed)
    people = np.unique(ch)
    idx_of = {c: np.where(ch == c)[0] for c in people}
    boots = [np.concatenate([idx_of[c] for c in rng.choice(people, len(people))]) for _ in range(B)]
    rows = []
    for t in range(T + 1):
        a = np.clip(df[f"p_A3_t{t}"].to_numpy(float), 1e-4, 1 - 1e-4)
        bs = [v for v in (_auc(y[ix], a[ix]) for ix in boots) if np.isfinite(v)]
        rows.append({"round": t, "AUC": _auc(y, a), "AUC_lo": np.percentile(bs, 2.5) if bs else np.nan,
                     "AUC_hi": np.percentile(bs, 97.5) if bs else np.nan, "within_AUC": within_auc(y, a, ch),
                     "logloss": log_loss(y, a, labels=[0, 1])})
    return pd.DataFrame(rows)


def aspect_table(df: pd.DataFrame, T: int) -> pd.DataFrame:
    """AUC of the twin's rating of each aspect against the true one (above the chooser's own mean)."""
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


CONTRASTS = [("A3", "A0"), ("A3", "A1"), ("A3", "A2"), ("ceiling", "A3")]
