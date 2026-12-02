# Stage 3 matching (2026-12-02 21:12)

- predictions: Stage 1 `crossfit_columbia_fda9a924_6dda762b4f60_fd5964fd.csv`; Stage 2 `../stage2/result/dry_mock`
- tau 0.1 (Hungarian on P(match)), theta 0.0 (deferred acceptance on P(dec)); P(match) = Phi2(Phi^-1 p_ij, Phi^-1 p_ji; r_wave), r from Stage 1
- 4 waves; a pair is in the market when it met and every source predicts both directions

True preferences: a partner is acceptable when the person said yes; partners are ranked by the `like` rating given after the date. A blocking pair = both said yes and each likes the other more than the partner they were given (or has none). Oracle = the same method on true preferences; random = mean of random maximum matchings. The random->oracle columns use one oracle for every method (Hungarian on true preferences), so 0 = random and 1 = oracle.

## Summary over waves

| source | method | waves | pairs | true matches | match rate | blocking pairs | people in a blocking pair | welfare / person | mean partner rank | welfare men - women | true matches: random->oracle | welfare / person: random->oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | da_men | 4.000 | 34.000 | 6.000 | 0.176 | 5.000 | 0.112 | 4.596 | 1.706 | 0.303 | -0.118 | -2.459 |
| A0 | da_women | 4.000 | 34.000 | 6.000 | 0.176 | 5.000 | 0.112 | 4.596 | 1.706 | 0.303 | -0.118 | -2.459 |
| A0 | hungarian | 4.000 | 39.000 | 6.000 | 0.154 | 3.000 | 0.067 | 5.247 | 1.692 | 0.101 | -0.118 | 0.387 |
| A1 | da_men | 4.000 | 36.000 | 6.000 | 0.167 | 4.000 | 0.090 | 4.702 | 1.694 | 0.163 | -0.118 | -1.993 |
| A1 | da_women | 4.000 | 36.000 | 6.000 | 0.167 | 4.000 | 0.090 | 4.702 | 1.694 | 0.163 | -0.118 | -1.993 |
| A1 | hungarian | 4.000 | 29.000 | 4.000 | 0.138 | 5.000 | 0.112 | 3.798 | 1.793 | 0.202 | -0.438 | -5.942 |
| A2 | da_men | 4.000 | 38.000 | 5.000 | 0.132 | 6.000 | 0.135 | 5.011 | 1.724 | 0.180 | -0.278 | -0.644 |
| A2 | da_women | 4.000 | 38.000 | 5.000 | 0.132 | 6.000 | 0.135 | 5.011 | 1.724 | 0.180 | -0.278 | -0.644 |
| A2 | hungarian | 4.000 | 34.000 | 4.000 | 0.118 | 6.000 | 0.135 | 4.618 | 1.625 | 0.169 | -0.438 | -2.361 |
| A3 | da_men | 4.000 | 39.000 | 7.000 | 0.179 | 3.000 | 0.067 | 5.124 | 1.763 | 0.202 | 0.042 | -0.153 |
| A3 | da_women | 4.000 | 39.000 | 7.000 | 0.179 | 3.000 | 0.067 | 5.124 | 1.763 | 0.202 | 0.042 | -0.153 |
| A3 | hungarian | 4.000 | 39.000 | 6.000 | 0.154 | 4.000 | 0.090 | 4.899 | 1.776 | 0.337 | -0.118 | -1.134 |
| oracle | da_men | 4.000 | 13.000 | 13.000 | 1.000 | 0.000 | 0.000 | 2.039 | 1.442 | 0.062 | 1.000 | -13.620 |
| oracle | da_women | 4.000 | 13.000 | 13.000 | 1.000 | 0.000 | 0.000 | 2.039 | 1.442 | 0.062 | 1.000 | -13.620 |
| oracle | hungarian | 4.000 | 37.000 | 13.000 | 0.351 | 1.000 | 0.022 | 5.388 | 1.541 | 0.129 | 1.000 | 1.000 |
| random | da_men | 4.000 | 38.995 | 6.740 | 0.173 | 3.435 | 0.077 | 5.159 | 1.686 | 0.185 | 0.000 | 0.000 |
| random | da_women | 4.000 | 38.995 | 6.740 | 0.173 | 3.435 | 0.077 | 5.159 | 1.686 | 0.185 | 0.000 | 0.000 |
| random | hungarian | 4.000 | 38.995 | 6.740 | 0.173 | 3.435 | 0.077 | 5.159 | 1.686 | 0.185 | 0.000 | 0.000 |

## Contrasts (sum over waves, 95% CI by resampling waves)

Negative d_blocking and positive d_true_matches favour the first source.

| contrast | method | d_blocking | d_blocking_lo | d_blocking_hi | d_true_matches | d_true_matches_lo | d_true_matches_hi |
|---|---|---|---|---|---|---|---|
| A3 - A1 | hungarian | -1.000 | -3.000 | 0.000 | 2.000 | 0.000 | 6.000 |
| A3 - A1 | da_men | -1.000 | -3.000 | 0.000 | 1.000 | -3.000 | 6.000 |
| A3 - A1 | da_women | -1.000 | -3.000 | 0.000 | 1.000 | -3.000 | 6.000 |
| A1 - A0 | hungarian | 2.000 | 0.000 | 4.000 | -2.000 | -4.000 | 0.000 |
| A1 - A0 | da_men | -1.000 | -3.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| A1 - A0 | da_women | -1.000 | -3.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| A2 - A0 | hungarian | 3.000 | 1.000 | 4.000 | -2.000 | -4.000 | 0.000 |
| A2 - A0 | da_men | 1.000 | -3.000 | 6.000 | -1.000 | -3.000 | 0.000 |
| A2 - A0 | da_women | 1.000 | -3.000 | 6.000 | -1.000 | -3.000 | 0.000 |
| A3 - A0 | hungarian | 1.000 | 0.000 | 3.000 | 0.000 | -4.000 | 5.000 |
| A3 - A0 | da_men | -2.000 | -4.000 | 0.000 | 1.000 | -3.000 | 6.000 |
| A3 - A0 | da_women | -2.000 | -4.000 | 0.000 | 1.000 | -3.000 | 6.000 |
| A0 - random | hungarian | -0.435 | -1.080 | 0.210 | -0.740 | -2.580 | 1.100 |
| A0 - random | da_men | 1.565 | -0.460 | 3.590 | -0.740 | -2.170 | 0.690 |
| A0 - random | da_women | 1.565 | -0.460 | 3.590 | -0.740 | -2.170 | 0.690 |
