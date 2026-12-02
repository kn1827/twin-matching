"""Stage 2: simulated speed dates between persona twins, with and without Big Five, and the A0-A4 arms.

Run from stage2/:
  python experiments/run_conversation.py --llm mock --max-dyads 10                       # dry run
  python experiments/run_conversation.py --llm ollama:qwen2.5:3b --personality none,own,shuffled
  python experiments/run_conversation.py --llm hf:Qwen/Qwen2.5-7B-Instruct --waves all --max-dyads 0

--personality  comma list of modes, each a full set of dates on the same dyads:
               none      no Big Five (population kappa, no style tilt)          arm A3
               own       the person's own Big Five proxy                         arm A3-B
               shuffled  the Big Five of another prompted person, same wave and gender   arm A3-Bx (placebo)
--bigfive      Big Five proxy runs (JSONL); by default only dyads whose two people both have a valid proxy
               are run ("prompted only"); --all-persons lifts that (people without a proxy get b = 0)
--policy       penetration (default) | random | twin (the twin picks its own turns)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

STAGE2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE2 / "src"))

from twinconv.engine import (Belief, DateSession, EngineConfig, PartnerPrior, Side, all_disclosable,  # noqa: E402
                             static_appraisal)
from twinconv.itembank import ROOT, load_speed_dating                       # noqa: E402
from twinconv.llm import LLM                                                # noqa: E402
from twinconv.personality import NONE, TRAITS, load_bigfive_proxy           # noqa: E402
from twinconv.readout import CONTRASTS, arm_scores, metrics, paired_bootstrap  # noqa: E402
from twinconv.twin import PersonaTwin                                       # noqa: E402

DEFAULT_BIGFIVE = ROOT / "datavastage1" / "bigfive_think_false_runs (1).jsonl"
MODES = ("none", "own", "shuffled")
ARM = {"none": "A3", "own": "A3-B", "shuffled": "A3-Bx"}


def md(df: pd.DataFrame, nd: int = 3) -> str:
    def cell(v):
        return "-" if isinstance(v, float) and np.isnan(v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False))


def select_dyads(pairs: pd.DataFrame, waves, max_dyads: int, rng, rows_ok: set[int] | None) -> pd.DataFrame:
    keys = set(zip(pairs["chooser"], pairs["chosen"]))
    d = pairs[[(b, a) in keys and a < b for a, b in zip(pairs["chooser"], pairs["chosen"])]]
    if rows_ok is not None:
        d = d[d["chooser"].isin(rows_ok) & d["chosen"].isin(rows_ok)]
    if waves != "all":
        d = d[d["wave"].isin(waves)]
    out = [g.iloc[rng.permutation(len(g))[:max_dyads]] if max_dyads > 0 else g for _, g in d.groupby("wave")]
    return pd.concat(out).sort_values(["wave", "chooser", "chosen"]).reset_index(drop=True)


def shuffled(proxy: dict[str, object], persons) -> dict[str, object]:
    """Each prompted person gets the Big Five of another prompted person of the same wave and gender
    (rotation inside the group; same gender in any wave when the group has one person)."""
    have = [p for p in persons if p.pid in proxy]
    out = {}
    for p in have:
        grp = [q for q in have if q.wave == p.wave and q.gender == p.gender]
        if len(grp) < 2:
            grp = [q for q in have if q.gender == p.gender]
        k = grp.index(p)
        out[p.pid] = proxy[grp[(k + 1) % len(grp)].pid]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--personality", default="none,own,shuffled", help="comma list of none | own | shuffled")
    ap.add_argument("--bigfive", default=str(DEFAULT_BIGFIVE))
    ap.add_argument("--all-persons", action="store_true", help="also dates with people who have no Big Five proxy")
    ap.add_argument("--policy", default="penetration", choices=["penetration", "random", "twin"])
    ap.add_argument("--rounds", type=int, default=None, help="rounds per date (default: config/params.yaml rounds_T)")
    ap.add_argument("--waves", default="all", help="comma list or 'all'")
    ap.add_argument("--max-dyads", type=int, default=0, help="dates per wave (0 = every eligible dyad)")
    ap.add_argument("--no-a2b", action="store_true", help="skip arm A2b (saves one appraisal per direction)")
    ap.add_argument("--a0", default=None, help="Stage 1 cross-fit CSV (default: newest in stage1/result/cache)")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    modes = [m.strip() for m in a.personality.split(",") if m.strip()]
    assert modes and all(m in MODES for m in modes), f"--personality takes {MODES}"
    rng = np.random.default_rng(a.seed)
    waves = "all" if a.waves == "all" else [int(w) for w in a.waves.split(",")]
    out = Path(a.out) if a.out else STAGE2 / "result" / f"conv_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)

    sd = load_speed_dating(Path(a.a0) if a.a0 else None)
    proxy = load_bigfive_proxy(Path(a.bigfive))
    by_pid = {p.pid: p for p in sd.persons}
    proxy = {pid: v for pid, v in proxy.items() if pid in by_pid}
    ok_rows = None if a.all_persons else {by_pid[pid].row for pid in proxy}
    source = {"none": {}, "own": proxy, "shuffled": shuffled(proxy, sd.persons)}
    dyads = select_dyads(sd.pairs, waves, a.max_dyads, rng, ok_rows)
    lab = sd.pairs.set_index(["chooser", "chosen"])
    cfg = EngineConfig.from_params(rounds=a.rounds, policy=a.policy, seed=a.seed)
    llm = LLM(a.llm, seed=a.seed)
    n_imp = int(sum(lab.loc[(int(r.chooser), int(r.chosen)), "a0_imputed"] + lab.loc[(int(r.chosen), int(r.chooser)),
                    "a0_imputed"] for r in dyads.itertuples()))
    print(f"a0: {sd.a0_source} (imputed for {n_imp} of {2 * len(dyads)} directions)\nBig Five proxy: {len(proxy)} "
          f"people\n{len(dyads)} dates in waves {sorted(dyads['wave'].unique())}, modes {modes}, llm {a.llm}, "
          f"policy {cfg.policy}, rounds {cfg.rounds}", flush=True)

    rows, t0 = [], time.time()
    sess_f = (out / "sessions.jsonl").open("w", encoding="utf-8")
    for mode in modes:
        twins: dict[int, PersonaTwin] = {}

        def twin_of(row: int) -> PersonaTwin:
            if row not in twins:
                p = sd.by_row[row]
                twins[row] = PersonaTwin(p, llm, source[mode].get(p.pid, NONE))
            return twins[row]

        for w, dw in dyads.groupby("wave"):
            prior = PartnerPrior([p for p in sd.persons if p.wave != w])     # training persons only
            for n, r in enumerate(dw.itertuples(index=False), 1):
                i, j = int(r.chooser), int(r.chosen)
                sess = DateSession(cfg, prior, np.random.default_rng([a.seed, i, j]))
                A = Side(sd.by_row[i], twin_of(i), float(lab.loc[(i, j), "a0"]), Belief(prior))
                B = Side(sd.by_row[j], twin_of(j), float(lab.loc[(j, i), "a0"]), Belief(prior))
                res = sess.run(A, B)
                res.update({"mode": mode, "wave": int(w)})
                sess_f.write(json.dumps(res) + "\n")
                for me, other in ((A, B), (B, A)):
                    s = res["sides"][me.person.pid]
                    a2b = ({"app_dec": np.nan, "app_like": np.nan} if a.no_a2b else
                           static_appraisal(me.twin, me.person, other.person, all_disclosable(other.person)))
                    key = (me.person.row, other.person.row)
                    own_b = proxy.get(me.person.pid, NONE).b              # the person's own proxy, for checks
                    rows.append({"mode": mode, "wave": int(w), "chooser": key[0], "chosen": key[1],
                                 "y": int(lab.loc[key, "y"]), "match": int(lab.loc[key, "match"]), "a0": me.a0,
                                 "a2a_dec": s["a2a"]["app_dec"], "a2a_like": s["a2a"]["app_like"],
                                 "a2b_dec": a2b["app_dec"], "a2b_like": a2b["app_like"],
                                 "aT": s["a_traj"][-1], "dec_T": s["final"]["app_dec"],
                                 "like_T": s["final"]["app_like"], "n_learned": s["n_learned"],
                                 "depth": s["depth_reached"], "belief_err_prior": s["belief_err_prior"],
                                 "belief_err_final": s["belief_err_final"], "n_ask": s["n_ask"], "n_tell": s["n_tell"],
                                 "abstract_share": s["abstract_share"], "kappa_mean": float(np.mean(s["kappa"])),
                                 **{f"b_{t}": own_b[k] for k, t in enumerate(TRAITS)},
                                 **{f"used_{t}": s["bigfive"][k] for k, t in enumerate(TRAITS)}})
                print(f"\r[{mode}] wave {w}: {n}/{len(dw)} dates  ({time.time() - t0:.0f}s, "
                      f"llm calls {llm.stats.calls}, cache {llm.stats.cache_hits})", end="", flush=True)
            print(flush=True)
    sess_f.close()

    df = pd.DataFrame(rows)
    df.to_csv(out / "directed_pairs.csv", index=False)
    report = [f"# Stage 2 conversation run ({time.strftime('%Y-%m-%d %H:%M')})", "",
              f"- LLM `{a.llm}`; policy `{cfg.policy}`; rounds {cfg.rounds}; kappa+ {cfg.kappa_plus}, "
              f"kappa- {cfg.kappa_minus}; beta+ {cfg.beta_plus}, beta- {cfg.beta_minus}, beta_delta {cfg.beta_delta}, "
              f"style gamma {cfg.style_gamma}",
              f"- a0: {sd.a0_source}; imputed for {n_imp} of {2 * len(dyads)} directions",
              f"- Big Five proxy: `{Path(a.bigfive).name}`, {len(proxy)} people with >= 1 valid trait; "
              f"{'all persons' if a.all_persons else 'prompted only: both people of every date have a proxy'}",
              f"- dates: {len(dyads)} in waves {sorted(dyads['wave'].unique().tolist())}; modes {modes}", ""]
    if llm.provider == "mock":
        report += ["> **mock LLM**: hash-based outputs, not a language model. These numbers only check that the "
                   "pipeline runs; they say nothing about twins.", ""]
    summary, a3 = {}, {}
    for mode in modes:
        d = df[df["mode"] == mode].reset_index(drop=True)
        if a.no_a2b:
            d["a2b_dec"], d["a2b_like"] = d["a2a_dec"], d["a2a_like"]
        scores, scheme = arm_scores(d, sd.data.rich, seed=a.seed)
        a3[ARM[mode]] = (d[["chooser", "chosen"]].to_numpy(), scores["A3"], d)
        m = metrics(d, scores)
        if a.no_a2b:
            m.loc[m["arm"] == "A2b", ["AUC", "within_AUC", "logloss", "Brier", "match_AUC"]] = np.nan
        bt = paired_bootstrap(d, scores, [c for c in CONTRASTS if not (a.no_a2b and "A2b" in c)], B=a.bootstrap,
                              seed=a.seed)
        info = pd.DataFrame([{"directed pairs": len(d), "dec rate": d["y"].mean(),
                              "items learned / side": d["n_learned"].mean(), "deepest tier": d["depth"].mean(),
                              "belief err prior": d["belief_err_prior"].mean(),
                              "belief err after": d["belief_err_final"].mean(), "mean kappa": d["kappa_mean"].mean()}])
        report += [f"## Personality `{mode}` (conversation arm {ARM[mode]})", "", f"Cross-fit: {scheme}.", "",
                   md(info), "", md(m), "", "Paired bootstrap over choosers (first minus second; log-loss: negative "
                   "= first is better):", "", md(bt), ""]
        if mode != "none":                                                # manipulation check, own proxy vs behaviour
            chk = []
            for t, col in (("E", "tell_share"), ("O", "abstract_share"), ("A", "kappa_mean"), ("N", "kappa_mean"),
                           ("C", "kappa_mean")):
                x = d[f"used_{t}"].to_numpy()
                v = (d["n_tell"] / (d["n_tell"] + d["n_ask"]).replace(0, np.nan)) if col == "tell_share" else d[col]
                ok = np.isfinite(x) & np.isfinite(v.to_numpy()) & (x != 0)
                rho = spearmanr(x[ok], v.to_numpy()[ok]).statistic if ok.sum() > 2 else np.nan
                chk.append({"trait used": t, "behaviour": col, "n": int(ok.sum()), "Spearman rho": float(rho)})
            report += ["Manipulation check (trait the twin was given vs what it did):", "", md(pd.DataFrame(chk)), ""]
        summary[mode] = {"metrics": m.to_dict("records"), "bootstrap": bt.to_dict("records"), "cv": scheme}

    if len(a3) > 1:                                                       # A3 across personality modes, same dyads
        keys = [v[0] for v in a3.values()]
        assert all((k == keys[0]).all() for k in keys), "modes ran different dyads"
        d0 = next(iter(a3.values()))[2]
        sc = {arm: v[1] for arm, v in a3.items()}
        pairs = [(x, y) for x, y in (("A3-B", "A3-Bx"), ("A3-B", "A3"), ("A3-Bx", "A3")) if x in sc and y in sc]
        report += ["## Big Five contrasts (same dates, different personality input)", "", md(metrics(d0, sc)), "",
                   md(paired_bootstrap(d0, sc, pairs, B=a.bootstrap, seed=a.seed)), ""]
    manifest = {"args": vars(a), "llm": llm.describe(), "llm_stats": llm.stats.as_dict(), "a0": sd.a0_source,
                "a0_imputed_directions": n_imp, "bigfive_people": len(proxy), "engine": cfg.__dict__,
                "n_dates": len(dyads), "seconds": round(time.time() - t0, 1), "results": summary}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
