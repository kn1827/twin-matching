"""Stage 2: simulated speed dates between persona twins, scored round by round, and the A0-A3 arms.

Run from stage2/:
  python experiments/run_conversation.py --llm mock --max-dyads 10                       # dry run
  python experiments/run_conversation.py --llm ollama:qwen2.5:3b --waves 1,2,3,4 --max-dyads 25
  python experiments/run_conversation.py --llm hf:Qwen/Qwen2.5-7B-Instruct --waves all --max-dyads 0

Each twin gets its person's pre-date profile, the partner's public items and self-ratings (halfway ones after
the midpoint) and a line on its own ratings of earlier partners tonight (twinconv/history.py). After every
round the twin gives like and P(dec); affinity moves from Stage 1's a0; six aspect scores are computed from it.
Outputs: AUC of a_t against dec for every round (best round), AUC per aspect, AUC of the four arms.
--policy  penetration (default) | random | twin (the twin picks its own turns)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

STAGE2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE2 / "src"))

from twinconv.engine import Belief, DateSession, EngineConfig, PartnerPrior, Side  # noqa: E402
from twinconv.history import ASPECTS, SELF, AspectModel, Calib, history_text      # noqa: E402
from twinconv.itembank import BANK, INTERESTS, _bin, load_speed_dating           # noqa: E402
from twinconv.llm import LLM                                                      # noqa: E402
from twinconv.readout import (CONTRASTS, HISTORY_COLS, arm_scores, aspect_table,  # noqa: E402
                              metrics, paired_bootstrap, round_table)
from twinconv.twin import PersonaTwin                                             # noqa: E402

INT_ITEMS = [f"int_{k}" for k in INTERESTS]


def md(df: pd.DataFrame, nd: int = 3) -> str:
    def cell(v):
        return "-" if isinstance(v, float) and np.isnan(v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False))


def select_dyads(pairs: pd.DataFrame, waves, max_dyads: int, rng) -> pd.DataFrame:
    keys = set(zip(pairs["chooser"], pairs["chosen"]))
    d = pairs[[(b, a) in keys and a < b for a, b in zip(pairs["chooser"], pairs["chosen"])]]
    if waves != "all":
        d = d[d["wave"].isin(waves)]
    out = [g.iloc[rng.permutation(len(g))[:max_dyads]] if max_dyads > 0 else g for _, g in d.groupby("wave")]
    return pd.concat(out).sort_values(["wave", "chooser", "chosen"]).reset_index(drop=True)


def given_self(row) -> dict[str, int]:
    """The partner's self-ratings at this date as item options (self_attr ... self_amb)."""
    out = {}
    for a in SELF:
        k = _bin(row[f"pself_{a}"], [2.5, 4.5, 6.5, 8.5])
        if k is not None:
            out[f"self_{a}"] = k
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--policy", default="penetration", choices=["penetration", "random", "twin"])
    ap.add_argument("--rounds", type=int, default=None, help="rounds per date (default: config/params.yaml rounds_T)")
    ap.add_argument("--waves", default="all", help="comma list or 'all'")
    ap.add_argument("--max-dyads", type=int, default=0, help="dates per wave (0 = every eligible dyad)")
    ap.add_argument("--a0", default=None, help="Stage 1 cross-fit CSV (default: newest in stage1/result/cache)")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    waves = "all" if a.waves == "all" else [int(w) for w in a.waves.split(",")]
    out = Path(a.out) if a.out else STAGE2 / "result" / f"conv_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)

    sd = load_speed_dating(Path(a.a0) if a.a0 else None)
    interests = np.array([[BANK[i].values[p.answers[i]] if i in p.answers else np.nan for i in INT_ITEMS]
                          for p in sorted(sd.persons, key=lambda p: p.row)])
    dyads = select_dyads(sd.pairs, waves, a.max_dyads, rng)
    lab = sd.pairs.set_index(["chooser", "chosen"])
    cfg = EngineConfig.from_params(rounds=a.rounds, policy=a.policy, seed=a.seed)
    T = cfg.rounds
    llm = LLM(a.llm, seed=a.seed)
    n_imp = int(sum(lab.loc[(int(r.chooser), int(r.chosen)), "a0_imputed"] + lab.loc[(int(r.chosen), int(r.chooser)),
                    "a0_imputed"] for r in dyads.itertuples()))
    print(f"a0: {sd.a0_source} (imputed for {n_imp} of {2 * len(dyads)} directions)\n{len(dyads)} dates in waves "
          f"{sorted(dyads['wave'].unique())}, llm {a.llm}, policy {cfg.policy}, rounds {T}", flush=True)

    rows, t0 = [], time.time()
    twins: dict[int, PersonaTwin] = {}
    sess_f = (out / "sessions.jsonl").open("w", encoding="utf-8")
    for w, dw in dyads.groupby("wave"):
        prior = PartnerPrior([p for p in sd.persons if p.wave != w])                 # training persons only
        calib = Calib.fit(sd.pairs[sd.pairs["wave"] != w], interests)               # training waves only
        for n, r in enumerate(dw.itertuples(index=False), 1):
            i, j = int(r.chooser), int(r.chosen)
            sides = []
            for me, other in ((i, j), (j, i)):
                row = lab.loc[(me, other)]
                twins.setdefault(me, PersonaTwin(sd.by_row[me], llm))
                sides.append(Side(sd.by_row[me], twins[me], float(row["a0"]), Belief(prior), given=given_self(row),
                                  history=history_text(row),
                                  aspects_model=AspectModel.build(row, calib, interests[me], INT_ITEMS)))
            A, B = sides
            res = DateSession(cfg, prior, np.random.default_rng([a.seed, i, j])).run(A, B)
            res["wave"] = int(w)
            sess_f.write(json.dumps(res) + "\n")
            for me, other in ((A, B), (B, A)):
                s = res["sides"][me.person.pid]
                key = (me.person.row, other.person.row)
                row = lab.loc[key]
                rec = {"wave": int(w), "chooser": key[0], "chosen": key[1], "y": int(row["y"]),
                       "match": int(row["match"]), "a0": me.a0, "order": row["order"],
                       **{c: row[c] for c in HISTORY_COLS}, **{f"lab_{x}": row[f"lab_{x}"] for x in ASPECTS},
                       "n_learned": s["n_learned"], "depth": s["depth_reached"],
                       "belief_err_prior": s["belief_err_prior"], "belief_err_final": s["belief_err_final"]}
                for t in range(T + 1):
                    rec[f"a_t{t}"], rec[f"dec_t{t}"], rec[f"like_t{t}"] = s["a_traj"][t], s["p_dec"][t], s["like"][t]
                    for x, v in zip(ASPECTS, s["aspects"][t]):
                        rec[f"s_{x}_t{t}"] = v
                rows.append(rec)
            print(f"\rwave {w}: {n}/{len(dw)} dates  ({time.time() - t0:.0f}s, llm calls {llm.stats.calls}, "
                  f"cache {llm.stats.cache_hits})", end="", flush=True)
        print(flush=True)
    sess_f.close()

    df = pd.DataFrame(rows)
    df.to_csv(out / "directed_pairs.csv", index=False)
    scores, scheme = arm_scores(df, T)
    m = metrics(df, scores)
    bt = paired_bootstrap(df, scores, CONTRASTS, B=a.bootstrap, seed=a.seed)
    rt = round_table(df, T, B=a.bootstrap, seed=a.seed)
    at = aspect_table(df, T)
    best = int(rt.loc[rt["AUC"].idxmax(), "round"])
    info = pd.DataFrame([{"directed pairs": len(df), "dec rate": df["y"].mean(),
                          "with history": float((df["h_n"] > 0).mean()), "items learned / side": df["n_learned"].mean(),
                          "deepest tier": df["depth"].mean(), "belief err prior": df["belief_err_prior"].mean(),
                          "belief err after": df["belief_err_final"].mean()}])
    report = [f"# Stage 2 conversation run ({time.strftime('%Y-%m-%d %H:%M')})", "",
              f"- LLM `{a.llm}`; policy `{cfg.policy}`; rounds {T}; kappa+ {cfg.kappa_plus}, kappa- {cfg.kappa_minus}",
              f"- a0: {sd.a0_source}; imputed for {n_imp} of {2 * len(dyads)} directions",
              f"- dates: {len(dyads)} in waves {sorted(dyads['wave'].unique().tolist())}; A1 cross-fit: {scheme}", ""]
    if llm.provider == "mock":
        report += ["> **mock LLM**: hash-based outputs, not a language model. These numbers only check that the "
                   "pipeline runs; they say nothing about twins.", ""]
    report += [md(info), "", "## Arms (A3 = Stage 2 after the last round)", "", md(m), "",
               "Paired bootstrap over choosers (first minus second; log-loss: negative = first is better):", "", md(bt),
               "", f"## AUC of the affinity a_t against dec, per round (best round: {best})", "",
               "Round 0 is Stage 1's a0; `twin_P(dec)_AUC` is the twin's own answer in that round (round 0 = arm A2).",
               "", md(rt), "", f"## AUC per aspect (computed score vs the rating given, above the chooser's own mean)",
               "", f"Column t{T} is the fixed 4-minute date.", "", md(at), ""]
    manifest = {"args": vars(a), "llm": llm.describe(), "llm_stats": llm.stats.as_dict(), "a0": sd.a0_source,
                "a0_imputed_directions": n_imp, "engine": cfg.__dict__, "n_dates": len(dyads),
                "seconds": round(time.time() - t0, 1), "best_round": best, "cv": scheme,
                "metrics": m.to_dict("records"), "bootstrap": bt.to_dict("records"),
                "rounds": rt.to_dict("records"), "aspects": at.to_dict("records")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
