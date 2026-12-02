# Stage 1: pre-date profiles -> directed a0 and mutual m0

Stage 1 answers one question: from the two people's pre-date profiles, how
likely is i to say "yes" to j? It runs entirely in code. **No language model is called at any step**,
whether at run time or during offline estimation.

* **Core**: Hoff's probit social relations regression (SRRM, eq. 10) for directed binary decisions.
  It yields a0(i->j) = Phi(eta_ij / s) and m0_ij = Phi2(eta_ij / s, eta_ji / s; r), plus the exact
  split eta = eta0 (profiles) + etaG (goal and interest similarity).
* **Missing data**: the missing-indicator method per block, with random per-person block masking
  during fitting.
* **Locked procedure**: the prior width and masking rate are chosen by nested leave-one-wave-out
  log loss with a 1-SE rule. The chosen configuration is fitted with a Gibbs sampler and the result is
  cross-fitted. Artifacts are stored hashed.

## Layout

```
stage1/
  config/stage1.yaml                 procedures, grids and priors only (no coefficient), spec 10.6
  src/stage1/
    features.py srrm.py              blocks + MIM, a0 / m0 / eta_blocks / LockedSRRM
    static.py schema.sql             run-time scoring -> SQLite tables of spec 10.2
    data/speed_dating.py             the Columbia CSV (the project's only dataset)
    offline/  probit.py gibbs.py estimate.py              (never imported at run time)
    metrics.py runner.py             evaluation, cluster bootstrap, experiment plumbing
  experiments/
    run_stage1.py                    cross-fit + evaluation (+ --lock final artifacts, --db static_scores)
    compare_baselines.py             Stage 1 vs strong profile-matching baselines from the literature
  tests/                             U1-U12 and the estimator tests
  artifacts/stage1/                  locked, hashed SRRM artifact (written by --lock)
```

## Install

Run every command from `stage1/`. Python 3.10 or later.

```bash
pip install -e ".[dev,baselines]"
```

## Data

One file for all three stages: `data/speed_dating/columbia_speed_dating.csv` at the repository root
(git-ignored; downloaded on first use). It is the original "Speed Dating Data.csv" (Fisman & Iyengar,
Columbia Business School, 21 waves, 2002-2004) with `iid`, `pid`, `wave`, `goal` and `field_cd`.
OpenML 40536 (no person ids) and the LLM Big Five proxy were dropped.

Only pre-date fields are used. The label is the directed decision (`dec`), and `match` means both
said yes.

### Columns used by Stage 1

A person's fields are read once, from that person's own rows.

| Role | Columns | How Stage 1 uses them |
|---|---|---|
| Identity / split | `iid`, `pid`, `wave` | chooser, chosen, leave-one-wave-out folds |
| Label | `dec`, `match` | directed yes / mutual yes (evaluation only) |
| Demographics (eta0, block `age`) | `age` | z-scored actor age, partner age, abs_age_gap |
| Gender (eta0) | `gender` | `actor_male` |
| Field (eta0, block `field`) | `field_cd` | same_field |
| Self-ratings (eta0, blocks `self_actor` / `self_partner`) | `sinc3_1`, `intel3_1`, `fun3_1`, `amb3_1` | 4 z-scored columns per side; `attr3_1` (appearance) is NOT used |
| Goal (etaG, block `goal`) | `goal` | same_goal (codes 1..6) |
| Interests (etaG, block `interests`) | `sports`, `tvsports`, `exercise`, `dining`, `museums`, `art`, `hiking`, `gaming`, `clubbing`, `reading`, `tv`, `theater`, `movies`, `concerts`, `music`, `shopping`, `yoga` | int_corr (Pearson, >= 8 common items, recomputed, not the file's `int_corr`) and Jaccard of the top-5 |

Not used by Stage 1 (pre-date, but outside the spec's feature list; the baselines in
`compare_baselines.py` do use them): `race`, `imprace`, `imprelig`, `date`, `go_out`, `exphappy`,
`career_c`, stated preferences `attr1_1 ... shar1_1`, `attr2_1 ... shar2_1`, `attr3_1`. Never used by
any method (during or after the date): `attr_o ... shar_o`, `like`, `prob`, `met`, `*_partner`,
`guess_prob_liked`, `dec_o`, and every `*_2` / `*_3`
follow-up column.

## Run

```bash
python experiments/run_stage1.py
```

```bash
python experiments/run_stage1.py --lock --db result/stage1.db
```

```bash
python experiments/compare_baselines.py
```

`--quick` / `--fast` use short chains and smaller grids for a smoke run. Results go to
`result/<time>_*/` (`report.md`, `comparison.md`, per-row predictions, metrics CSV). The Stage 1
cross-fit is cached in `result/cache/`, keyed by the data, settings and code hashes.

## Baseline comparison

`experiments/compare_baselines.py` compares exactly one technique, the full Stage 1, with no
ablation. Its docstring lists each baseline and where it comes from:

* logistic regression and profile cosine similarity (the only published Speed Dating
  profile-matching numbers we found);
* RECON with harmonic aggregation (RecSys);
* random forest (Joel, Eastwick & Finkel 2017, *Psychological Science*);
* XGBoost, CatBoost and EBM (KDD / NeurIPS);
* FM and DeepFM (ICDM / IJCAI);
* optionally TabPFN v2 (*Nature* 2025).

Every method uses the same protocol: leave one wave out, with tuning only on the training waves. The
script reports pooled and within-chooser AUC, match AUC, log loss, Brier and ECE. It also reports a
paired cluster bootstrap over choosers and a TOST test on the AUC difference with SESOI 0.03.

## Result (21 waves, leave-one-wave-out cross-fit, 2026-12-02)

| metric | value [95% CI] |
|---|---|
| AUC (directed decision) | 0.566 [0.545, 0.585] |
| within-chooser AUC | 0.564 [0.545, 0.582] |
| match AUC (m0) | 0.558 [0.531, 0.584] |
| log loss | 0.674 [0.667, 0.682] |

Report: `result/20261202-205708_stage1/report.md`; cache read by Stage 2 and Stage 3:
`result/cache/crossfit_columbia_*.csv`.

Deviations from the spec and conventions chosen here are listed in [CHANGELOG.md](CHANGELOG.md).

## Tests

```bash
python -m pytest
```
