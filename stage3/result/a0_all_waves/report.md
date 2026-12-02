# Stage 3 matching (2026-12-02 01:22)

- predictions: Stage 1 `crossfit_columbia_fda9a924_0e285a46cb24_829c1012_6204169a.csv`
- tau 0.1 (Hungarian on P(match)), theta 0.0 (deferred acceptance on P(dec)); P(match) = Phi2(Phi^-1 p_ij, Phi^-1 p_ji; r_wave), r from Stage 1
- 21 waves; a pair is in the market when it met and every source predicts both directions

True preferences: a partner is acceptable when the person said yes; partners are ranked by the `like` rating given after the date. A blocking pair = both said yes and each likes the other more than the partner they were given (or has none). Oracle = the same method on true preferences; random = mean of random maximum matchings. The random->oracle columns use one oracle for every method (Hungarian on true preferences), so 0 = random and 1 = oracle.

## Summary over waves

| source | method | waves | pairs | true matches | match rate | blocking pairs | people in a blocking pair | welfare / person | mean partner rank | welfare men - women | true matches: random->oracle | welfare / person: random->oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | da_men | 21.000 | 268.000 | 55.000 | 0.205 | 230.000 | 0.452 | 6.015 | 7.710 | 0.200 | 0.060 | 0.134 |
| A0 | da_women | 21.000 | 268.000 | 55.000 | 0.205 | 230.000 | 0.452 | 6.015 | 7.710 | 0.200 | 0.060 | 0.134 |
| A0 | hungarian | 21.000 | 268.000 | 54.000 | 0.201 | 238.000 | 0.466 | 5.948 | 7.948 | 0.235 | 0.054 | 0.082 |
| oracle | da_men | 21.000 | 174.000 | 174.000 | 1.000 | 0.000 | 0.000 | 4.923 | 3.601 | 0.035 | 0.811 | -0.724 |
| oracle | da_women | 21.000 | 167.000 | 167.000 | 1.000 | 0.000 | 0.000 | 4.745 | 3.588 | 0.061 | 0.767 | -0.864 |
| oracle | hungarian | 21.000 | 268.000 | 204.000 | 0.761 | 52.000 | 0.136 | 7.116 | 4.781 | 0.005 | 1.000 | 1.000 |
| random | da_men | 21.000 | 268.000 | 45.500 | 0.170 | 251.190 | 0.483 | 5.844 | 8.146 | 0.158 | 0.000 | 0.000 |
| random | da_women | 21.000 | 268.000 | 45.500 | 0.170 | 251.190 | 0.483 | 5.844 | 8.146 | 0.158 | 0.000 | 0.000 |
| random | hungarian | 21.000 | 268.000 | 45.500 | 0.170 | 251.190 | 0.483 | 5.844 | 8.146 | 0.158 | 0.000 | 0.000 |

## Contrasts (sum over waves, 95% CI by resampling waves)

Negative d_blocking and positive d_true_matches favour the first source.

| contrast | method | d_blocking | d_blocking_lo | d_blocking_hi | d_true_matches | d_true_matches_lo | d_true_matches_hi |
|---|---|---|---|---|---|---|---|
| A0 - random | hungarian | -13.190 | -43.981 | 20.391 | 8.500 | -2.287 | 18.946 |
| A0 - random | da_men | -21.190 | -68.086 | 25.452 | 9.500 | -2.894 | 21.901 |
| A0 - random | da_women | -21.190 | -68.086 | 25.452 | 9.500 | -2.894 | 21.901 |
