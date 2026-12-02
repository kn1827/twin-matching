"""Stage 2 input from earlier dates of the same night, and the algorithm that turns the twin's affinity into
six aspect scores.

Leakage rule. For the date of chooser i with partner j in slot `order` o of the night, only this enters:
  * i's own ratings of the partners i met EARLIER that night (order < o): count, mean and spread of each of
    the six aspects and of `like` (i's rating habit);
  * j's self-ratings: attr3_1 ... amb3_1 (filled in before the event), replaced by attr3_s ... amb3_s (filled
    in at the halfway point) when the date comes after the midpoint (o > round / 2) and j answered them;
  * i's own importance weights attr1_1 ... shar1_1 (before the event), normalised to sum 1.
Nothing measured at or after the current date enters. The ratings i gives j at this date are labels only.

Aspect scores of one side after round t, on the chooser's own 0-10 scale:
  q0_a  what the twin infers about the partner on aspect a, in SD units:
        rho_a * z(partner self-rating) for attr .. amb,
        rho_shar * z(interest similarity under the twin's current belief about the partner) for shar;
  z_t   the twin's affinity after round t, standardised: (logit a_t - mean logit a0) / sd logit a0;
  q     the vector closest to q0 whose importance-weighted sum equals z_t (the person's own stated weights w):
        q = q0 + w (z_t - w.q0) / |w|^2;
  s_a   = mu_a + sd_a * q_a, with (mu, sd) the person's rating habit from earlier dates, shrunk to the
        population, clipped to [0, 10].
rho, the population means and SDs are fitted on the training waves of the cross-fit fold only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ASPECTS = ("attr", "sinc", "intel", "fun", "amb", "shar")
SELF = ASPECTS[:5]                               # Columbia has no self-rating of "shared interests"
RATINGS = ASPECTS + ("like",)
LABEL = {"attr": "attractive", "sinc": "sincere", "intel": "intelligent", "fun": "fun", "amb": "ambitious",
         "shar": "shared interests", "like": "overall liking"}
SHRINK = 3.0                                     # prior weight (in dates) of the population habit
EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def attach(pairs: pd.DataFrame, index: dict[str, int], csv_path) -> pd.DataFrame:
    """Add to Stage 1's directed pairs: the date slot, the ratings given (labels), the chooser's history,
    the partner's self-ratings available at that date and the chooser's importance weights."""
    need = {"iid", "pid", "order", "round", *RATINGS, *(f"{a}1_1" for a in ASPECTS),
            *(f"{a}3_{s}" for a in SELF for s in ("1", "s"))}
    raw = pd.read_csv(csv_path, encoding="latin-1", usecols=lambda c: c in need).dropna(subset=["pid"])
    raw["chooser"] = raw["iid"].astype(int).astype(str).map(index)
    raw["chosen"] = raw["pid"].astype(int).astype(str).map(index)
    raw = raw.dropna(subset=["chooser", "chosen"]).drop_duplicates(["chooser", "chosen"])
    raw[["chooser", "chosen"]] = raw[["chooser", "chosen"]].astype(int)
    raw = raw.sort_values(["chooser", "order"]).reset_index(drop=True)

    out = raw[["chooser", "chosen", "order", "round"]].copy()
    for k in RATINGS:
        out[f"r_{k}"] = raw[k].to_numpy(float)
    g = out.groupby("chooser")
    for k in RATINGS:                                    # history: earlier dates only (shifted cumulative sums)
        x = out[f"r_{k}"]
        n = g[f"r_{k}"].transform(lambda s: s.notna().cumsum().shift(fill_value=0))
        s1 = x.fillna(0).groupby(out["chooser"]).transform(lambda s: s.cumsum().shift(fill_value=0))
        s2 = (x.fillna(0) ** 2).groupby(out["chooser"]).transform(lambda s: s.cumsum().shift(fill_value=0))
        out[f"h_n_{k}"] = n
        out[f"h_mean_{k}"] = np.where(n > 0, s1 / n.clip(lower=1), np.nan)
        out[f"h_var_{k}"] = np.where(n > 1, (s2 - s1 ** 2 / n.clip(lower=1)) / (n - 1).clip(lower=1), np.nan)
    out["h_n"] = out["h_n_like"]

    person = raw.groupby("chooser").first()               # person-level pre-date / halfway answers
    s1 = person[[f"{a}3_1" for a in SELF]].to_numpy(float)
    ss = person[[f"{a}3_s" for a in SELF]].to_numpy(float) if f"{SELF[0]}3_s" in person else np.full_like(s1, np.nan)
    pos = person.index.get_indexer(out["chosen"])
    after = (out["order"] > out["round"] / 2).to_numpy()[:, None]
    p1 = np.where(pos[:, None] >= 0, s1[pos], np.nan)
    ps = np.where(pos[:, None] >= 0, ss[pos], np.nan)
    pself = np.where(after & np.isfinite(ps), ps, p1)
    for c, a in enumerate(SELF):
        out[f"pself_{a}"] = pself[:, c]
    out["pself_halfway"] = (after[:, 0] & np.isfinite(ps).any(1)).astype(int)

    w = person[[f"{a}1_1" for a in ASPECTS]].to_numpy(float)
    tot = np.nansum(w, 1, keepdims=True)
    w = np.where(tot > 0, np.nan_to_num(w) / np.where(tot > 0, tot, 1), np.nan)
    pos = person.index.get_indexer(out["chooser"])
    for c, a in enumerate(ASPECTS):
        out[f"w_{a}"] = w[pos, c]

    for a in ASPECTS:                                     # labels: above the chooser's own mean on that aspect
        r = out[f"r_{a}"]
        m = r.groupby(out["chooser"]).transform("mean")
        out[f"lab_{a}"] = np.where(r.notna(), (r > m).astype(float), np.nan)
    keep = [c for c in out.columns if c not in pairs.columns or c in ("chooser", "chosen")]
    return pairs.merge(out[keep], on=["chooser", "chosen"], how="left")


def interest_sim(A: np.ndarray, B: np.ndarray, min_items: int = 5) -> np.ndarray:
    """Row-wise Pearson correlation of two interest matrices (nan-aware)."""
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    ok = np.isfinite(A) & np.isfinite(B)
    n = ok.sum(1)
    a = np.where(ok, A, 0.0)
    b = np.where(ok, B, 0.0)
    ma, mb = a.sum(1) / np.maximum(n, 1), b.sum(1) / np.maximum(n, 1)
    da, db = np.where(ok, A - ma[:, None], 0.0), np.where(ok, B - mb[:, None], 0.0)
    den = np.sqrt((da ** 2).sum(1) * (db ** 2).sum(1))
    return np.where((n >= min_items) & (den > 0), (da * db).sum(1) / np.where(den > 0, den, 1), np.nan)


def _corr(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 else 0.0


@dataclass
class Calib:
    """Population constants of the aspect algorithm, fitted on training waves only."""
    pop_mu: np.ndarray            # (7,) mean rating given, per aspect + like
    pop_sd: np.ndarray            # (7,)
    self_mu: np.ndarray           # (5,) mean partner self-rating
    self_sd: np.ndarray
    sim_mu: float                 # interest similarity of the pairs
    sim_sd: float
    rho: np.ndarray               # (6,) corr(evidence, rating centred on the rater), clipped to [0, 1]
    la_mu: float                  # logit a0
    la_sd: float

    @staticmethod
    def fit(train: pd.DataFrame, interests: np.ndarray) -> "Calib":
        R = train[[f"r_{k}" for k in RATINGS]].to_numpy(float)
        C = R - train[[f"r_{k}" for k in RATINGS]].groupby(train["chooser"]).transform("mean").to_numpy(float)
        P = train[[f"pself_{a}" for a in SELF]].to_numpy(float)
        sim = interest_sim(interests[train["chooser"].to_numpy()], interests[train["chosen"].to_numpy()])
        rho = [_corr(P[:, c], C[:, c]) for c in range(5)] + [_corr(sim, C[:, 5])]
        la = _logit(train["a0"].to_numpy())
        return Calib(np.nanmean(R, 0), np.nanstd(R, 0), np.nanmean(P, 0), np.nanstd(P, 0) + 1e-9,
                     float(np.nanmean(sim)), float(np.nanstd(sim)) + 1e-9, np.clip(rho, 0.0, 1.0),
                     float(la.mean()), float(la.std()) + 1e-9)


@dataclass
class AspectModel:
    """The aspect algorithm for one chooser at one date (see the module docstring)."""
    calib: Calib
    mu: np.ndarray                # (6,) chooser's habit, shrunk
    sd: np.ndarray
    w: np.ndarray                 # (6,) importance weights, sum 1
    q_self: np.ndarray            # (5,) rho * z(partner self-rating); 0 when missing
    own_int: np.ndarray           # chooser's interests (item values), nan = unknown
    int_items: list[str]          # item ids of the interests, same order

    @staticmethod
    def build(row, calib: Calib, own_int: np.ndarray, int_items: list[str]) -> "AspectModel":
        k = np.arange(6)
        n = np.array([row[f"h_n_{a}"] for a in ASPECTS], float)
        m = np.array([row[f"h_mean_{a}"] for a in ASPECTS], float)
        v = np.array([row[f"h_var_{a}"] for a in ASPECTS], float)
        n = np.nan_to_num(n)
        mu = (n * np.nan_to_num(m) + SHRINK * calib.pop_mu[k]) / (n + SHRINK)
        var = (np.where(np.isfinite(v), (n - 1).clip(0) * v, 0.0) + SHRINK * calib.pop_sd[k] ** 2) \
            / ((n - 1).clip(0) + SHRINK)
        w = np.array([row[f"w_{a}"] for a in ASPECTS], float)
        w = w if np.isfinite(w).all() and w.sum() > 0 else np.full(6, 1 / 6)
        ps = np.array([row[f"pself_{a}"] for a in SELF], float)
        q_self = np.nan_to_num(calib.rho[:5] * (ps - calib.self_mu) / calib.self_sd)
        return AspectModel(calib, mu, np.sqrt(var), w, q_self, own_int, int_items)

    def q0(self, belief=None) -> np.ndarray:
        q = np.zeros(6)
        q[:5] = self.q_self
        if belief is not None:
            mu, _ = belief.posterior()
            theirs = np.array([mu[belief.p.index[i]] if i in belief.p.index else np.nan for i in self.int_items])
            s = interest_sim(self.own_int, theirs)[0]
            if np.isfinite(s):
                q[5] = self.calib.rho[5] * (s - self.calib.sim_mu) / self.calib.sim_sd
        return q

    def scores(self, a_t: float, belief=None) -> np.ndarray:
        z = (float(_logit(a_t)) - self.calib.la_mu) / self.calib.la_sd
        q0, w = self.q0(belief), self.w
        q = q0 + w * (z - w @ q0) / (w @ w)
        return np.clip(self.mu + self.sd * q, 0.0, 10.0)


def history_text(row) -> str:
    """What the twin is told about its own earlier dates tonight (counts and means only)."""
    n = int(np.nan_to_num(row["h_n"]))
    if n == 0:
        return "This is your first date tonight."
    parts = [f"{LABEL[k]} {row[f'h_mean_{k}']:.1f}" for k in RATINGS if np.isfinite(row[f"h_mean_{k}"])]
    return (f"Earlier tonight you met {n} other {'person' if n == 1 else 'people'}; on average you rated them "
            f"(out of 10): " + ", ".join(parts) + ".")
