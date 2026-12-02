"""Stage 3: one-to-one matching per wave on predicted P(dec), P(match); scored on true preferences.

  python experiments/run_matching.py                                   # A0 (Stage 1) on every wave
  python experiments/run_matching.py --stage2 ../stage2/result/dry_mock --mode own   # Stage 2 arms, same market

Methods: hungarian (max-weight on P(match), tau), da_men / da_women (deferred acceptance on P(dec), theta).
References: oracle (the same method on true preferences) and random (mean of --random draws).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

STAGE3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE3 / "src"))

from twinmatch.market import a0_predictions, latest_a0, load_truth, markets, stage2_predictions, wave_r  # noqa: E402
from twinmatch.match import da_men, da_women, evaluate, hungarian, oracle, random_matching  # noqa: E402

PARAMS = STAGE3.parent / "config" / "params.yaml"
METHODS = ("hungarian", "da_men", "da_women")
COUNTS = ["pairs", "true_matches", "welfare", "welfare_men", "welfare_women", "rank_sum", "ranked", "blocking",
          "in_blocking", "people"]


def run_methods(p_mw, p_wm, pm, avail, tau, theta) -> dict:
    return {"hungarian": hungarian(pm, avail, tau), "da_men": da_men(p_mw, p_wm, avail, theta),
            "da_women": da_women(p_mw, p_wm, avail, theta)}


def summarize(g: pd.DataFrame) -> pd.Series:
    s = g[COUNTS].sum()
    return pd.Series({"waves": g["wave"].nunique(), "pairs": s["pairs"], "true matches": s["true_matches"],
                      "match rate": s["true_matches"] / s["pairs"] if s["pairs"] else np.nan,
                      "blocking pairs": s["blocking"], "people in a blocking pair": s["in_blocking"] / s["people"],
                      "welfare / person": s["welfare"] / s["people"], "mean partner rank": s["rank_sum"] / s["ranked"]
                      if s["ranked"] else np.nan, "welfare men - women": (s["welfare_men"] - s["welfare_women"])
                      / s["people"]})


def wave_bootstrap(per_wave: pd.DataFrame, a: str, b: str, method: str, B: int, seed: int) -> dict:
    """Difference a - b in total blocking pairs and true matches, CI by resampling waves."""
    x = per_wave[per_wave["method"] == method].pivot_table(index="wave", columns="source",
                                                           values=["blocking", "true_matches"])
    waves = x.index.to_numpy()
    rng = np.random.default_rng(seed)
    out = {"contrast": f"{a} - {b}", "method": method}
    for v in ("blocking", "true_matches"):
        d = (x[(v, a)] - x[(v, b)]).to_numpy()
        boots = [d[rng.integers(len(waves), size=len(waves))].sum() for _ in range(B)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.update({f"d_{v}": d.sum(), f"d_{v}_lo": lo, f"d_{v}_hi": hi})
    return out


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main(argv=None) -> None:
    cfg = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))["matching"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a0", default=None, help="Stage 1 cross-fit CSV (default: newest in stage1/result/cache)")
    ap.add_argument("--stage2", default=None, help="a Stage 2 run directory; its arms are matched on its own market")
    ap.add_argument("--mode", default="own", help="Stage 2 personality mode to read (none | own | shuffled)")
    ap.add_argument("--tau", type=float, default=cfg["tau"])
    ap.add_argument("--theta", type=float, default=cfg["theta"])
    ap.add_argument("--random", type=int, default=200, help="random matchings per wave")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out) if a.out else STAGE3 / "result" / f"match_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)

    a0_path = Path(a.a0) if a.a0 else latest_a0()
    truth, rich = load_truth()
    preds = a0_predictions(a0_path)
    if a.stage2:
        s2 = stage2_predictions(Path(a.stage2), a.mode, rich).drop(columns=["p_A0"])
        preds = preds.merge(s2, on=["chooser", "chosen"], how="inner")      # one market for every source
    r = wave_r(a0_path)
    rng = np.random.default_rng(a.seed)

    rows, matches = [], []
    for w, t, srcs in markets(truth, preds, r):
        found = {(s, m): pairs for s, (p_mw, p_wm, pm) in srcs.items()
                 for m, pairs in run_methods(p_mw, p_wm, pm, t["avail"], a.tau, a.theta).items()}
        found.update({("oracle", m): pairs for m, pairs in oracle(t).items()})
        for (s, m), pairs in found.items():
            rows.append({"wave": w, "source": s, "method": m, **evaluate(pairs, t)})
            matches += [{"wave": w, "source": s, "method": m, "man": int(t["men"][i]), "woman": int(t["women"][j])}
                        for i, j in pairs]
        rand = pd.DataFrame([evaluate(random_matching(t["avail"], rng), t) for _ in range(a.random)]).mean()
        rows += [{"wave": w, "source": "random", "method": m, **rand.to_dict()} for m in METHODS]
    per_wave = pd.DataFrame(rows)
    per_wave.to_csv(out / "per_wave.csv", index=False)
    pd.DataFrame(matches).to_csv(out / "matchings.csv", index=False)

    summ = per_wave.groupby(["source", "method"]).apply(summarize, include_groups=False).reset_index()
    for v in ("true matches", "welfare / person"):                   # share of the random -> oracle gap closed
        ref = summ.set_index(["source", "method"])[v]              # one oracle: Hungarian on true preferences
        lo, hi = ref[("random", "hungarian")], ref[("oracle", "hungarian")]
        summ[f"{v}: random->oracle"] = (summ[v] - lo) / (hi - lo) if hi != lo else np.nan
    summ.to_csv(out / "summary.csv", index=False)

    sources = [s for s in per_wave["source"].unique() if s not in ("oracle", "random")]
    pairs = [(s, "A0") for s in sources if s != "A0"] + [("A0", "random")]
    if "A3+A1" in sources and "A1" in sources:
        pairs.insert(0, ("A3+A1", "A1"))
    con = pd.DataFrame([wave_bootstrap(per_wave, x, y, m, a.bootstrap, a.seed) for x, y in pairs for m in METHODS])

    report = [f"# Stage 3 matching ({time.strftime('%Y-%m-%d %H:%M')})", "",
              f"- predictions: Stage 1 `{a0_path.name}`" + (f"; Stage 2 `{a.stage2}` mode `{a.mode}`" if a.stage2 else ""),
              f"- tau {a.tau} (Hungarian on P(match)), theta {a.theta} (deferred acceptance on P(dec)); "
              f"P(match) = Phi2(Phi^-1 p_ij, Phi^-1 p_ji; r_wave), r from Stage 1",
              f"- {per_wave['wave'].nunique()} waves; a pair is in the market when it met and every source predicts "
              f"both directions", "",
              "True preferences: a partner is acceptable when the person said yes; partners are ranked by the "
              "`like` rating given after the date. A blocking pair = both said yes and each likes the other more "
              "than the partner they were given (or has none). Oracle = the same method on true preferences; "
              "random = mean of random maximum matchings. The random->oracle columns use one oracle for every method "
              "(Hungarian on true preferences), so 0 = random and 1 = oracle.", "",
              "## Summary over waves", "", md(summ), "",
              "## Contrasts (sum over waves, 95% CI by resampling waves)", "",
              "Negative d_blocking and positive d_true_matches favour the first source.", "", md(con), ""]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"args": vars(a), "a0": a0_path.name, "r": r,
                                                   "seconds": round(time.time() - t0, 1)}, indent=2, default=str),
                                       encoding="utf-8")
    print("\n".join(report))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
