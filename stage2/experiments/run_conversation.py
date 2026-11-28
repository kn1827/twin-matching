"""Stage 2: simulated speed dates between twins, and the A0-A4 evaluation arms.

Run from stage2/:
  python experiments/run_conversation.py --twin both --llm mock --waves 1,2 --max-dyads 10     # dry run
  python experiments/run_conversation.py --twin persona --llm hf:Qwen/Qwen2.5-7B-Instruct --waves all
  python experiments/run_conversation.py --twin agent --llm openai:gpt-4o-mini --policy twin

--twin     persona (Argyle et al. 2023, lightest) | agent (Park et al. 2023, heaviest) | both
--llm      mock | hf:<model> | openai:<model> | ollama:<model>   (same LLM under both designs)
--policy   penetration (default, the same for every design) | random | twin (designs with L2 choose their
           own turns; others fall back to penetration)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

STAGE2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE2 / "src"))

from twinconv.contract import check_twin                                   # noqa: E402
from twinconv.engine import (Belief, DateSession, EngineConfig, PartnerPrior, Side, all_disclosable,  # noqa: E402
                             static_appraisal)
from twinconv.itembank import load_speed_dating                            # noqa: E402
from twinconv.llm import LLM                                               # noqa: E402
from twinconv.readout import CONTRASTS, arm_scores, metrics, paired_bootstrap  # noqa: E402
from twinconv.twins import REGISTRY, make_twin                             # noqa: E402
from twinconv.twins.agent import make_embedder                             # noqa: E402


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
    out = []
    for w, g in d.groupby("wave"):
        out.append(g.iloc[rng.permutation(len(g))[:max_dyads]] if max_dyads > 0 else g)
    return pd.concat(out).sort_values(["wave", "chooser", "chosen"]).reset_index(drop=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", default="both", choices=sorted(REGISTRY) + ["both"])
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--policy", default="penetration", choices=["penetration", "random", "twin"])
    ap.add_argument("--rounds", type=int, default=None, help="rounds per date (default: config/params.yaml rounds_T)")
    ap.add_argument("--waves", default="1,2,3", help="comma list or 'all'")
    ap.add_argument("--max-dyads", type=int, default=15, help="dates per wave (0 = every dyad)")
    ap.add_argument("--no-a2b", action="store_true", help="skip arm A2b (saves one appraisal per direction)")
    ap.add_argument("--embed", default="hash", help="agent memory embedding: hash | st:<sentence-transformers model>")
    ap.add_argument("--a0", default=None, help="Stage 1 cross-fit CSV (default: newest in stage1/result/cache)")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    designs = sorted(REGISTRY) if a.twin == "both" else [a.twin]
    waves = "all" if a.waves == "all" else [int(w) for w in a.waves.split(",")]
    out = Path(a.out) if a.out else STAGE2 / "result" / f"conv_{time.strftime('%Y%m%d-%H%M%S')}_{a.twin}"
    out.mkdir(parents=True, exist_ok=True)

    sd = load_speed_dating(Path(a.a0) if a.a0 else None)
    dyads = select_dyads(sd.pairs, waves, a.max_dyads, rng)
    lab = sd.pairs.set_index(["chooser", "chosen"])
    cfg = EngineConfig.from_params(rounds=a.rounds, policy=a.policy, seed=a.seed)
    llm = LLM(a.llm, seed=a.seed)
    embedder = make_embedder(a.embed)
    print(f"a0: {sd.a0_source}\n{len(dyads)} dates in waves {sorted(dyads['wave'].unique())}, designs {designs}, "
          f"llm {a.llm}, policy {cfg.policy}, rounds {cfg.rounds}", flush=True)

    rows, t0, parse_flags = [], time.time(), {}
    sess_f = (out / "sessions.jsonl").open("w", encoding="utf-8")
    for design in designs:
        twins: dict[int, object] = {}

        def twin_of(row: int):
            if row not in twins:
                twins[row] = make_twin(design, sd.by_row[row], llm, embedder=embedder)
                bad = check_twin(twins[row])
                if bad:
                    raise TypeError(f"{design} twin breaks the contract: {bad}")
            return twins[row]

        for w, dw in dyads.groupby("wave"):
            prior = PartnerPrior([p for p in sd.persons if p.wave != w])     # training persons only
            for n, r in enumerate(dw.itertuples(index=False), 1):
                i, j = int(r.chooser), int(r.chosen)
                sess = DateSession(cfg, prior, np.random.default_rng([a.seed, i, j]))
                A = Side(sd.by_row[i], twin_of(i), float(lab.loc[(i, j), "a0"]), Belief(prior))
                B = Side(sd.by_row[j], twin_of(j), float(lab.loc[(j, i), "a0"]), Belief(prior))
                res = sess.run(A, B)
                res.update({"design": design, "wave": int(w)})
                sess_f.write(json.dumps(res) + "\n")
                for me, other in ((A, B), (B, A)):
                    s = res["sides"][me.person.pid]
                    if a.no_a2b:
                        a2b = {"app_dec": np.nan, "app_like": np.nan}
                    else:
                        a2b = static_appraisal(me.twin, me.person, other.person, all_disclosable(other.person))
                    key = (me.person.row, other.person.row)
                    rows.append({"design": design, "wave": int(w), "chooser": key[0], "chosen": key[1],
                                 "y": int(lab.loc[key, "y"]), "match": int(lab.loc[key, "match"]), "a0": me.a0,
                                 "a2a_dec": s["a2a"]["app_dec"], "a2a_like": s["a2a"]["app_like"],
                                 "a2b_dec": a2b["app_dec"], "a2b_like": a2b["app_like"],
                                 "aT": s["a_traj"][-1], "dec_T": s["final"]["app_dec"],
                                 "like_T": s["final"]["app_like"], "n_learned": s["n_learned"],
                                 "depth": s["depth_reached"], "belief_err_prior": s["belief_err_prior"],
                                 "belief_err_final": s["belief_err_final"], "reflections": s["reflections"]})
                print(f"\r[{design}] wave {w}: {n}/{len(dw)} dates  ({time.time() - t0:.0f}s, "
                      f"llm calls {llm.stats.calls}, cache {llm.stats.cache_hits})", end="", flush=True)
            print(flush=True)
        parse_flags[design] = dict(sum((t.out.flags for t in twins.values()), Counter()))
    sess_f.close()

    df = pd.DataFrame(rows)
    df.to_csv(out / "directed_pairs.csv", index=False)
    report = [f"# Stage 2 conversation run ({time.strftime('%Y-%m-%d %H:%M')})", "",
              f"- designs: {designs}; LLM `{a.llm}`; policy `{cfg.policy}`; rounds {cfg.rounds}; "
              f"kappa+ {cfg.kappa_plus}, kappa- {cfg.kappa_minus}",
              f"- a0: {sd.a0_source}", f"- dates: {len(dyads)} in waves {sorted(dyads['wave'].unique().tolist())}",
              ""]
    if llm.provider == "mock":
        report += ["> **mock LLM**: hash-based outputs, not a language model. These numbers only check that the "
                   "pipeline runs; they say nothing about twins.", ""]
    summary = {}
    for design in designs:
        d = df[df["design"] == design].reset_index(drop=True)
        if a.no_a2b:
            d["a2b_dec"], d["a2b_like"] = d["a2a_dec"], d["a2a_like"]
        scores, scheme = arm_scores(d, sd.data.rich, seed=a.seed)
        m = metrics(d, scores)
        if a.no_a2b:
            m.loc[m["arm"] == "A2b", ["AUC", "within_AUC", "logloss", "Brier", "match_AUC"]] = np.nan
        bt = paired_bootstrap(d, scores, [c for c in CONTRASTS if not (a.no_a2b and "A2b" in c)], B=a.bootstrap,
                              seed=a.seed)
        info = pd.DataFrame([{"directed pairs": len(d), "dec rate": d["y"].mean(),
                              "items learned / date side": d["n_learned"].mean(),
                              "deepest tier": d["depth"].mean(),
                              "belief error prior": d["belief_err_prior"].mean(),
                              "belief error after date": d["belief_err_final"].mean()}])
        report += [f"## Twin `{design}`", "", f"Cross-fit: {scheme}.", "", md(info), "", md(m), "",
                   "Paired bootstrap over choosers (first minus second; log-loss: negative = first is better):", "",
                   md(bt), ""]
        summary[design] = {"metrics": m.to_dict("records"), "bootstrap": bt.to_dict("records"), "cv": scheme}
    manifest = {"args": vars(a), "llm": llm.describe(), "llm_stats": llm.stats.as_dict(), "output_parse_flags": parse_flags, "a0": sd.a0_source,
                "engine": cfg.__dict__, "n_dates": len(dyads), "seconds": round(time.time() - t0, 1),
                "results": summary}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
