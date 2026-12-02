# Stage 2 conversation run (2026-12-02 21:11)

- LLM `mock`; policy `penetration`; rounds 6; kappa+ 0.25, kappa- 0.35
- a0: Stage 1 SRRM cross-fit (crossfit_columbia_fda9a924_6dda762b4f60_fd5964fd.csv); imputed for 0 of 200 directions
- dates: 100 in waves [1, 2, 3, 4]; A1 cross-fit: leave-one-wave-out

> **mock LLM**: hash-based outputs, not a language model. These numbers only check that the pipeline runs; they say nothing about twins.

| directed pairs | dec rate | with history | items learned / side | deepest tier | belief err prior | belief err after |
|---|---|---|---|---|---|---|
| 200 | 0.425 | 0.905 | 12.000 | 2.585 | 0.658 | 0.348 |

## Arms (A3 = Stage 2 after the last round)

| arm | AUC | within_AUC | logloss | Brier | match_AUC |
|---|---|---|---|---|---|
| A0 | 0.570 | 0.488 | 0.677 | 0.242 | 0.554 |
| A1 | 0.650 | 0.464 | 0.653 | 0.230 | 0.607 |
| A2 | 0.499 | 0.476 | 0.942 | 0.318 | 0.515 |
| A3 | 0.480 | 0.432 | 0.730 | 0.266 | 0.373 |

Paired bootstrap over choosers (first minus second; log-loss: negative = first is better):

| contrast | dAUC | dAUC_lo | dAUC_hi | dLogloss | dLogloss_lo | dLogloss_hi |
|---|---|---|---|---|---|---|
| A3 - A0 | -0.090 | -0.205 | 0.033 | 0.053 | 0.003 | 0.096 |
| A3 - A1 | -0.170 | -0.307 | -0.040 | 0.077 | -0.004 | 0.155 |
| A3 - A2 | -0.018 | -0.117 | 0.077 | -0.212 | -0.331 | -0.093 |

## AUC of the affinity a_t against dec, per round (best round: 0)

Round 0 is Stage 1's a0; `twin_P(dec)_AUC` is the twin's own answer in that round (round 0 = arm A2).

| round | AUC | AUC_lo | AUC_hi | within_AUC | logloss | twin_P(dec)_AUC |
|---|---|---|---|---|---|---|
| 0 | 0.570 | 0.471 | 0.670 | 0.488 | 0.677 | 0.499 |
| 1 | 0.533 | 0.446 | 0.621 | 0.482 | 0.697 | 0.490 |
| 2 | 0.486 | 0.400 | 0.572 | 0.503 | 0.721 | 0.465 |
| 3 | 0.451 | 0.382 | 0.521 | 0.485 | 0.740 | 0.452 |
| 4 | 0.479 | 0.407 | 0.556 | 0.533 | 0.721 | 0.520 |
| 5 | 0.534 | 0.468 | 0.611 | 0.500 | 0.706 | 0.549 |
| 6 | 0.480 | 0.412 | 0.558 | 0.432 | 0.730 | 0.448 |

## AUC per aspect (computed score vs the rating given, above the chooser's own mean)

Column t6 is the fixed 4-minute date.

| aspect | n | t0 | t1 | t2 | t3 | t4 | t5 | t6 |
|---|---|---|---|---|---|---|---|---|
| attr | 199 | 0.559 | 0.488 | 0.481 | 0.497 | 0.470 | 0.463 | 0.451 |
| sinc | 197 | 0.458 | 0.455 | 0.414 | 0.454 | 0.489 | 0.548 | 0.523 |
| intel | 197 | 0.455 | 0.504 | 0.454 | 0.552 | 0.558 | 0.553 | 0.519 |
| fun | 192 | 0.559 | 0.473 | 0.445 | 0.502 | 0.493 | 0.480 | 0.496 |
| amb | 184 | 0.408 | 0.406 | 0.407 | 0.428 | 0.467 | 0.483 | 0.484 |
| shar | 174 | 0.454 | 0.458 | 0.403 | 0.424 | 0.460 | 0.459 | 0.499 |
