# A0 vs A1 on every directed pair (2026-12-02 21:14)

- 8368 directed pairs, 21 waves; A1 cross-fit: leave-one-wave-out; a0: Stage 1 SRRM cross-fit (crossfit_columbia_fda9a924_6dda762b4f60_fd5964fd.csv)
- first date of the night (no history): 6.7% of rows

| arm | AUC | within_AUC | logloss | Brier | match_AUC |
|---|---|---|---|---|---|
| A0 | 0.566 | 0.564 | 0.674 | 0.241 | 0.560 |
| A1 | 0.599 | 0.535 | 0.667 | 0.237 | 0.534 |

Paired bootstrap over choosers:

| contrast | dAUC | dAUC_lo | dAUC_hi | dLogloss | dLogloss_lo | dLogloss_hi |
|---|---|---|---|---|---|---|
| A1 - A0 | 0.033 | 0.013 | 0.053 | -0.007 | -0.013 | -0.001 |
