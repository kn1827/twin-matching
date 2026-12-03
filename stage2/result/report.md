# Stage 2 conversation run (2026-12-02 16:27)

- LLM `hf:Qwen/Qwen2.5-3B-Instruct`; policy `penetration`; rounds 6; kappa+ 0.25, kappa- 0.35
- a0: Stage 1 SRRM cross-fit (crossfit_columbia_fda9a924_6dda762b4f60_fd5964fd.csv); imputed for 0 of 200 directions
- dates: 100 in waves [1, 2, 3, 4]; A1 cross-fit: leave-one-wave-out

| directed pairs | dec rate | with history | items learned / side | deepest tier | belief err prior | belief err after |
|---|---|---|---|---|---|---|
| 200 | 0.425 | 0.905 | 12.000 | 2.855 | 0.658 | 0.348 |

## Arms (A3 = Stage 2 after the last round)

| arm | AUC | within_AUC | logloss | Brier | match_AUC |
|---|---|---|---|---|---|
| A0 | 0.570 | 0.488 | 0.677 | 0.242 | 0.554 |
| A1 | 0.650 | 0.464 | 0.653 | 0.230 | 0.607 |
| A2 | 0.518 | 0.557 | 1.654 | 0.472 | 0.505 |
| A3 | 0.481 | 0.512 | 1.136 | 0.396 | 0.493 |

Paired bootstrap over choosers (first minus second; log-loss: negative = first is better):

| contrast | dAUC | dAUC_lo | dAUC_hi | dLogloss | dLogloss_lo | dLogloss_hi |
|---|---|---|---|---|---|---|
| A3 - A0 | -0.089 | -0.225 | 0.046 | 0.459 | 0.290 | 0.649 |
| A3 - A1 | -0.169 | -0.279 | -0.057 | 0.483 | 0.300 | 0.675 |
| A3 - A2 | -0.037 | -0.147 | 0.056 | -0.518 | -0.703 | -0.339 |

## AUC of the affinity a_t against dec, per round (best round: 0)

Round 0 is Stage 1's a0; `twin_P(dec)_AUC` is the twin's own answer in that round (round 0 = arm A2).

| round | AUC | AUC_lo | AUC_hi | within_AUC | logloss | twin_P(dec)_AUC |
|---|---|---|---|---|---|---|
| 0 | 0.570 | 0.472 | 0.665 | 0.488 | 0.677 | 0.518 |
| 1 | 0.526 | 0.444 | 0.608 | 0.580 | 0.747 | 0.508 |
| 2 | 0.505 | 0.427 | 0.580 | 0.476 | 0.845 | 0.489 |
| 3 | 0.484 | 0.404 | 0.560 | 0.503 | 0.926 | 0.469 |
| 4 | 0.480 | 0.401 | 0.560 | 0.476 | 1.005 | 0.471 |
| 5 | 0.476 | 0.400 | 0.554 | 0.476 | 1.078 | 0.474 |
| 6 | 0.481 | 0.403 | 0.559 | 0.512 | 1.136 | 0.494 |

## AUC per aspect (computed score vs the rating given, above the chooser's own mean)

Column t6 is the fixed 4-minute date.

| aspect | n | t0 | t1 | t2 | t3 | t4 | t5 | t6 |
|---|---|---|---|---|---|---|---|---|
| attr | 199 | 0.559 | 0.531 | 0.496 | 0.470 | 0.468 | 0.478 | 0.488 |
| sinc | 197 | 0.458 | 0.517 | 0.519 | 0.498 | 0.510 | 0.524 | 0.535 |
| intel | 197 | 0.455 | 0.520 | 0.468 | 0.475 | 0.475 | 0.465 | 0.469 |
| fun | 192 | 0.559 | 0.536 | 0.467 | 0.502 | 0.476 | 0.477 | 0.480 |
| amb | 184 | 0.408 | 0.405 | 0.434 | 0.451 | 0.449 | 0.429 | 0.425 |
| shar | 174 | 0.454 | 0.506 | 0.491 | 0.508 | 0.497 | 0.485 | 0.470 |
