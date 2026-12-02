"""Inputs of Stage 3: true preferences (Columbia), Stage 1 a0 and r, Stage 2 arm scores, one market per wave.

Person indices are Stage 1's (row k of its loader = k-th smallest iid), the same as in Stage 1's cross-fit cache and
in Stage 2's directed_pairs.csv. Every matrix of a market is man x woman.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[3]
STAGE1_SRC, STAGE2_SRC = ROOT / "stage1" / "src", ROOT / "stage2" / "src"
STAGE1_CACHE = ROOT / "stage1" / "result" / "cache"


def _use(src: Path) -> None:
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def latest_a0(dataset: str = "columbia") -> Path:
    files = [p for p in STAGE1_CACHE.glob(f"crossfit_{dataset}_*.csv") if not p.name.endswith("_waves.csv")]
    if not files:
        raise FileNotFoundError(f"no Stage 1 cross-fit cache in {STAGE1_CACHE}; run stage1/experiments/run_stage1.py")
    return max(files, key=lambda p: p.stat().st_mtime)


def load_truth() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Directed rows (wave, chooser, chosen, y = dec, match, like, man = chooser is a man) and Stage 1's person table."""
    _use(STAGE1_SRC)
    from stage1.data.speed_dating import ensure_file, load
    data = load("columbia", download=False)
    iid = np.array([int(p.pid) for p in data.personas])
    man = np.array([p.gender == 1 for p in data.personas])
    raw = pd.read_csv(ensure_file("columbia", download=False), encoding="latin-1", low_memory=False,
                      usecols=["iid", "pid", "like"]).dropna(subset=["pid"])
    like = raw.drop_duplicates(["iid", "pid"]).set_index(["iid", "pid"])["like"]
    t = data.pairs.copy()
    t["like"] = like.reindex(pd.MultiIndex.from_arrays([iid[t["chooser"]], iid[t["chosen"]].astype(float)])).to_numpy()
    t["man"] = man[t["chooser"]]
    return t, data.rich


def a0_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["chooser", "chosen", "a0"]).rename(columns={"a0": "p_A0"})


def wave_r(a0_path: Path) -> dict[int, float]:
    """Stage 1's residual correlation r of the two directions, per wave (the fold that held that wave out)."""
    w = pd.read_csv(a0_path.with_name(a0_path.stem + "_waves.csv"))
    return dict(zip(w["wave"].astype(int), w["r"].astype(float)))


def stage2_predictions(run_dir: Path, mode: str, rich: pd.DataFrame) -> pd.DataFrame:
    """Cross-fitted P(dec) of every Stage 2 arm, recomputed from a run's directed_pairs.csv."""
    _use(STAGE2_SRC)
    from twinconv.readout import arm_scores
    d = pd.read_csv(Path(run_dir) / "directed_pairs.csv")
    d = d[d["mode"] == mode].reset_index(drop=True)
    if d.empty:
        raise ValueError(f"{run_dir} has no rows for personality mode {mode!r}")
    if d["a2b_dec"].isna().all():                                     # run with --no-a2b
        d["a2b_dec"], d["a2b_like"] = d["a2a_dec"], d["a2a_like"]
    scores, _ = arm_scores(d, rich)
    out = d[["chooser", "chosen"]].copy()
    for arm, p in scores.items():
        out[f"p_{arm}"] = p
    return out


def p_match(p_ij, p_ji, r: float) -> np.ndarray:
    """P(both say yes) = Phi2(Phi^-1(p_ij), Phi^-1(p_ji); r), the same form as Stage 1's m0."""
    _use(STAGE1_SRC)
    from stage1.srrm import bvn_cdf
    clip = lambda p: np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return bvn_cdf(ndtri(clip(p_ij)), ndtri(clip(p_ji)), r)


def markets(truth: pd.DataFrame, preds: pd.DataFrame, r: dict[int, float]):
    """Yield (wave, truth matrices, {source: (p_mw, p_wm, p_match)}) for every wave in preds. A pair is available
    when both directions have a truth row and every source predicts both directions."""
    src = [c for c in preds.columns if c.startswith("p_")]
    d = truth.merge(preds, on=["chooser", "chosen"], how="inner").dropna(subset=src)
    for w, g in d.groupby("wave"):
        men = np.sort(pd.unique(pd.concat([g.loc[g["man"], "chooser"], g.loc[~g["man"], "chosen"]])))
        women = np.sort(pd.unique(pd.concat([g.loc[~g["man"], "chooser"], g.loc[g["man"], "chosen"]])))
        if len(men) == 0 or len(women) == 0:
            continue
        mi, wi = {p: k for k, p in enumerate(men)}, {p: k for k, p in enumerate(women)}
        shape = (len(men), len(women))
        m = {k: np.full(shape, np.nan) for k in ("like_mw", "like_wm", "dec_mw", "dec_wm", "match")}
        side = {s: (np.full(shape, np.nan), np.full(shape, np.nan)) for s in src}
        P = g[src].to_numpy(float)                                    # "p_A3+A1" is no valid attribute name
        for n, row in enumerate(g.itertuples(index=False)):
            a, b = (mi[row.chooser], wi[row.chosen]) if row.man else (mi[row.chosen], wi[row.chooser])
            k = "mw" if row.man else "wm"
            m[f"like_{k}"][a, b], m[f"dec_{k}"][a, b], m["match"][a, b] = row.like, row.y, row.match
            for c, s in enumerate(src):
                side[s][0 if row.man else 1][a, b] = P[n, c]
        avail = np.isfinite(m["dec_mw"]) & np.isfinite(m["dec_wm"])
        t = {"avail": avail, "match": np.nan_to_num(m["match"]).astype(int),
             **{k: m[k] for k in ("like_mw", "like_wm", "dec_mw", "dec_wm")}, "men": men, "women": women}
        out = {}
        for s in src:
            p_mw, p_wm = np.nan_to_num(side[s][0]), np.nan_to_num(side[s][1])
            out[s[2:]] = (p_mw, p_wm, np.where(avail, p_match(p_mw, p_wm, r.get(int(w), 0.0)), 0.0))
        yield int(w), t, out
