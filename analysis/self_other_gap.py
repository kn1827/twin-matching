"""Self-reported vs partner-rated traits on the whole Columbia Speed Dating dataset.

Question: are self-reported trait scores (attr3_1, sinc3_1, ... "how do you rate yourself", 1-10, filled
before the event) a usable profile signal, compared with how partners rate the same person on the night
(attr_o, sinc_o, ... = partner's rating of this person)?

Per trait, three angles (person = iid with a self score and >= MIN_RATERS partner ratings):
  1. Bias      : self - mean(partner ratings). Mean, Cohen's dz, % of people who over-rate, MAE.
  2. Agreement : r(self, partner mean) vs r(partners half A, partners half B), i.e. does the person agree
                 with strangers as well as strangers agree with each other.
  3. Validity  : AUC for the partner's yes (dec_o) on one date, scored by (a) the self score or
                 (b) the mean rating given by the OTHER partners of that person (leave-one-out, so no leak).
Same for attr5_1.. ("how do you think others perceive you"), a meta-perception, where present (waves 10+).
95% CIs bootstrap persons (cluster bootstrap). Robustness: per wave and per gender.

Run:  .venv/Scripts/python analysis/self_other_gap.py   -> reports/self_other_gap.{md,csv}
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
TRAITS = {"attr": "ngoại hình", "sinc": "chân thành", "intel": "thông minh", "fun": "vui tính", "amb": "tham vọng"}
MIN_RATERS = 4
B = 1000
rng = np.random.default_rng(0)


def auc(score, y):
    ok = ~np.isnan(score)
    s, y = score[ok], y[ok]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def person_table(d, t, self_col):
    """One row per person: self score, partner mean, split-half partner means."""
    rows = []
    for iid, g in d.groupby("iid"):
        r = g[f"{t}_o"].dropna().to_numpy()
        s = g[self_col].iloc[0]
        if len(r) < MIN_RATERS or np.isnan(s):
            continue
        r = rng.permutation(r)
        rows.append((iid, g["wave"].iloc[0], g["gender"].iloc[0], s, r.mean(), r[::2].mean(), r[1::2].mean()))
    return pd.DataFrame(rows, columns=["iid", "wave", "gender", "self", "other", "half_a", "half_b"])


def date_table(d, t, self_col):
    """One row per date: partner's yes, self score, leave-one-out mean of the other partners' ratings."""
    x = d[["iid", "wave", "gender", "dec_o", self_col, f"{t}_o"]].copy()
    g = x.groupby("iid")[f"{t}_o"]
    s, n = g.transform("sum"), g.transform("count")
    own = x[f"{t}_o"]
    x["loo"] = np.where(own.notna(), (s - own.fillna(0)) / (n - 1), s / n)
    x.loc[(n - own.notna()) < MIN_RATERS - 1, "loo"] = np.nan
    return x.rename(columns={self_col: "self"}).dropna(subset=["self", "loo"])


def stats(p, dt):
    diff = p["self"] - p["other"]
    y = dt["dec_o"].to_numpy()
    return {
        "n_person": len(p), "n_date": len(dt),
        "self_mean": p["self"].mean(), "other_mean": p["other"].mean(),
        "bias": diff.mean(), "dz": diff.mean() / diff.std(), "pct_over": (diff > 0).mean() * 100,
        "mae": diff.abs().mean(),
        "r_self_other": np.corrcoef(p["self"], p["other"])[0, 1],
        "r_other_other": np.corrcoef(p["half_a"], p["half_b"])[0, 1],
        "auc_self": auc(dt["self"].to_numpy(float), y), "auc_others": auc(dt["loo"].to_numpy(float), y),
    }


def boot(p, dt):
    """Cluster bootstrap over persons; numpy only (pandas per replicate is ~100x slower)."""
    keys = ("bias", "r_self_other", "r_other_other", "auc_self", "auc_others")
    P = p[["self", "other", "half_a", "half_b"]].to_numpy()
    dt = dt[dt["iid"].isin(p["iid"])]
    pos = {i: k for k, i in enumerate(p["iid"])}
    code = dt["iid"].map(pos).to_numpy()
    order = np.argsort(code, kind="stable")
    D = dt[["dec_o", "self", "loo"]].to_numpy(float)[order]
    start = np.searchsorted(code[order], np.arange(len(p) + 1))
    out = []
    for _ in range(B):
        s = rng.integers(0, len(p), len(p))
        pb = P[s]
        rows = np.concatenate([np.arange(start[i], start[i + 1]) for i in s])
        db = D[rows]
        y = db[:, 0]
        out.append([(pb[:, 0] - pb[:, 1]).mean(), np.corrcoef(pb[:, 0], pb[:, 1])[0, 1],
                    np.corrcoef(pb[:, 2], pb[:, 3])[0, 1], auc(db[:, 1], y), auc(db[:, 2], y)])
    lo, hi = np.nanpercentile(out, [2.5, 97.5], axis=0)
    return {f"{k}_lo": l for k, l in zip(keys, lo)} | {f"{k}_hi": h for k, h in zip(keys, hi)}


def md(df, fmt="{:.3f}"):
    f = lambda v: fmt.format(v) if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    d = pd.read_csv(ROOT / "data/speed_dating/columbia_speed_dating.csv", encoding="latin1")
    overall, by_wave, by_gender = [], [], []
    for src, suffix in (("self (3_1)", "3_1"), ("meta (5_1)", "5_1")):
        for t, vi in TRAITS.items():
            p, dt = person_table(d, t, f"{t}{suffix}"), date_table(d, t, f"{t}{suffix}")
            if p.empty:
                continue
            overall.append({"source": src, "trait": t, "vi": vi} | stats(p, dt) | boot(p, dt))
            for w in sorted(p["wave"].unique()):
                pw, dw = p[p.wave == w], dt[dt.wave == w]
                if len(pw) >= 8:
                    by_wave.append({"source": src, "trait": t, "wave": w} | stats(pw, dw))
            for gnd, name in ((0, "nữ"), (1, "nam")):
                by_gender.append({"source": src, "trait": t, "gender": name}
                                 | stats(p[p.gender == gnd], dt[dt.gender == gnd]))
    o, w, g = pd.DataFrame(overall), pd.DataFrame(by_wave), pd.DataFrame(by_gender)

    # robustness: in how many waves does each claim hold
    rob = w.groupby(["source", "trait"]).apply(lambda x: pd.Series({
        "waves": len(x),
        "bias>0": (x.bias > 0).sum(),
        "r_oo>r_so": (x.r_other_other > x.r_self_other).sum(),
        "auc_others>auc_self": (x.auc_others > x.auc_self).sum(),
    }), include_groups=False).reset_index()

    out = ROOT / "reports"
    o.to_csv(out / "self_other_gap.csv", index=False)
    w.to_csv(out / "self_other_gap_by_wave.csv", index=False)
    ci = lambda r, k, f="{:.2f}": f"{f.format(r[k])} [{f.format(r[k+'_lo'])}, {f.format(r[k+'_hi'])}]"
    lines = ["# Tự đánh giá vs người khác đánh giá — Columbia Speed Dating (toàn bộ 21 wave)", "",
             f"Person = iid có điểm tự khai và ≥{MIN_RATERS} partner chấm. CI 95% = bootstrap theo người (B={B}).",
             "bias = tự khai − TB partner chấm; r_so = r(tự khai, TB partner); r_oo = r(nửa partner A, nửa B);",
             "AUC = dự đoán partner nói yes (dec_o) bằng điểm tự khai vs bằng TB điểm của *các partner khác* (leave-one-out).", "",
             "| nguồn | trait | n người | tự khai | partner | bias [CI] | dz | % tự nâng | MAE | r_so [CI] | r_oo [CI] | AUC tự khai [CI] | AUC người khác [CI] |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in o.iterrows():
        lines.append(f"| {r.source} | {r.trait} ({r.vi}) | {r.n_person} | {r.self_mean:.2f} | {r.other_mean:.2f} | "
                     f"{ci(r,'bias')} | {r.dz:.2f} | {r.pct_over:.0f}% | {r.mae:.2f} | {ci(r,'r_self_other')} | "
                     f"{ci(r,'r_other_other')} | {ci(r,'auc_self',  '{:.3f}')} | {ci(r,'auc_others', '{:.3f}')} |")
    lines += ["", "## Độ vững theo wave (số wave mà khẳng định đúng / tổng wave có ≥8 người)", "",
              md(rob), "", "## Theo giới", "",
              g[["source", "trait", "gender", "n_person", "bias", "r_self_other", "r_other_other", "auc_self", "auc_others"]]
              .pipe(md)]
    (out / "self_other_gap.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'self_other_gap.md'}")  # Windows console is cp1258, can't print the Vietnamese table


if __name__ == "__main__":
    main()
