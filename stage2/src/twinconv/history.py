"""Stage 2 input from earlier dates of the same night (leakage-safe), and the chooser's rating habit.

Leakage rule. For the date of chooser i with partner j in slot `order` o of the night, only this enters:
  * i's own ratings of the partners i met EARLIER that night (order < o): count, mean and spread of each of
    the six aspects and of `like` (i's rating habit);
  * j's self-ratings: attr3_1 ... amb3_1 (filled in before the event), replaced by attr3_s ... amb3_s (filled
    in at the halfway point) when the date comes after the midpoint (o > round / 2) and j answered them;
    used by the decision algorithm only, never told to a twin;
  * i's own importance weights attr1_1 ... shar1_1 (before the event), normalised to sum 1.
Nothing measured at or after the current date enters. The ratings i gives j at this date are labels (and the
training input of the decision algorithm on OTHER waves, readout.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ASPECTS = ("attr", "sinc", "intel", "fun", "amb", "shar")
SELF = ASPECTS[:5]                               # Columbia has no self-rating of "shared interests"
RATINGS = ASPECTS + ("like",)
LABEL = {"attr": "attractive", "sinc": "sincere", "intel": "intelligent", "fun": "fun", "amb": "ambitious",
         "shar": "shared interests", "like": "overall liking"}
SHRINK = 3.0                                     # prior weight (in dates) of the population habit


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


def habit(d: pd.DataFrame, pop_mu: np.ndarray, pop_sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The chooser's rating habit per aspect (rows x 6): mean and SD of the ratings given on earlier dates
    tonight, shrunk to the population (pop_mu, pop_sd, fitted on training waves) with weight SHRINK dates."""
    n = np.nan_to_num(d[[f"h_n_{a}" for a in ASPECTS]].to_numpy(float))
    m = np.nan_to_num(d[[f"h_mean_{a}" for a in ASPECTS]].to_numpy(float))
    v = d[[f"h_var_{a}" for a in ASPECTS]].to_numpy(float)
    mu = (n * m + SHRINK * pop_mu) / (n + SHRINK)
    var = (np.where(np.isfinite(v), (n - 1).clip(0) * v, 0.0) + SHRINK * pop_sd ** 2) / ((n - 1).clip(0) + SHRINK)
    return mu, np.sqrt(var)


def history_text(row) -> str:
    """What the twin is told about its own earlier dates tonight (counts and means only)."""
    n = int(np.nan_to_num(row["h_n"]))
    if n == 0:
        return "This is your first date tonight."
    parts = [f"{LABEL[k]} {row[f'h_mean_{k}']:.1f}" for k in RATINGS if np.isfinite(row[f"h_mean_{k}"])]
    return (f"Earlier tonight you met {n} other {'person' if n == 1 else 'people'}; on average you rated them "
            f"(out of 10): " + ", ".join(parts) + ".")
