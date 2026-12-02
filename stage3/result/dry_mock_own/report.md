# Stage 3 matching (2026-12-02 01:23)

- predictions: Stage 1 `crossfit_columbia_fda9a924_0e285a46cb24_829c1012_6204169a.csv`; Stage 2 `../stage2/result/dry_mock` mode `own`
- tau 0.1 (Hungarian on P(match)), theta 0.0 (deferred acceptance on P(dec)); P(match) = Phi2(Phi^-1 p_ij, Phi^-1 p_ji; r_wave), r from Stage 1
- 4 waves; a pair is in the market when it met and every source predicts both directions

True preferences: a partner is acceptable when the person said yes; partners are ranked by the `like` rating given after the date. A blocking pair = both said yes and each likes the other more than the partner they were given (or has none). Oracle = the same method on true preferences; random = mean of random maximum matchings. The random->oracle columns use one oracle for every method (Hungarian on true preferences), so 0 = random and 1 = oracle.

## Summary over waves

| source | method | waves | pairs | true matches | match rate | blocking pairs | people in a blocking pair | welfare / person | mean partner rank | welfare men - women | true matches: random->oracle | welfare / person: random->oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | da_men | 4.000 | 13.000 | 4.000 | 0.308 | 3.000 | 0.125 | 3.438 | 3.038 | -0.229 | 0.442 | 0.430 |
| A0 | da_women | 4.000 | 13.000 | 4.000 | 0.308 | 3.000 | 0.125 | 3.438 | 3.038 | -0.229 | 0.442 | 0.430 |
| A0 | hungarian | 4.000 | 13.000 | 3.000 | 0.231 | 6.000 | 0.167 | 3.292 | 3.346 | -0.125 | 0.163 | 0.181 |
| A1 | da_men | 4.000 | 13.000 | 3.000 | 0.231 | 10.000 | 0.271 | 3.188 | 3.577 | -0.021 | 0.163 | 0.003 |
| A1 | da_women | 4.000 | 13.000 | 3.000 | 0.231 | 10.000 | 0.271 | 3.188 | 3.577 | -0.021 | 0.163 | 0.003 |
| A1 | hungarian | 4.000 | 11.000 | 1.000 | 0.091 | 10.000 | 0.271 | 2.771 | 3.432 | 0.146 | -0.395 | -0.709 |
| A2a | da_men | 4.000 | 13.000 | 3.000 | 0.231 | 4.000 | 0.125 | 3.104 | 3.577 | 0.229 | 0.163 | -0.140 |
| A2a | da_women | 4.000 | 13.000 | 3.000 | 0.231 | 4.000 | 0.125 | 3.104 | 3.577 | 0.229 | 0.163 | -0.140 |
| A2a | hungarian | 4.000 | 13.000 | 4.000 | 0.308 | 5.000 | 0.146 | 3.125 | 3.558 | 0.083 | 0.442 | -0.104 |
| A2b | da_men | 4.000 | 13.000 | 3.000 | 0.231 | 4.000 | 0.146 | 3.188 | 3.327 | 0.021 | 0.163 | 0.003 |
| A2b | da_women | 4.000 | 13.000 | 3.000 | 0.231 | 5.000 | 0.188 | 3.208 | 3.365 | 0.083 | 0.163 | 0.038 |
| A2b | hungarian | 4.000 | 13.000 | 3.000 | 0.231 | 7.000 | 0.208 | 3.042 | 3.962 | 0.042 | 0.163 | -0.246 |
| A3 | da_men | 4.000 | 13.000 | 5.000 | 0.385 | 3.000 | 0.125 | 3.396 | 3.519 | -0.146 | 0.721 | 0.359 |
| A3 | da_women | 4.000 | 13.000 | 5.000 | 0.385 | 3.000 | 0.125 | 3.396 | 3.519 | -0.146 | 0.721 | 0.359 |
| A3 | hungarian | 4.000 | 13.000 | 3.000 | 0.231 | 10.000 | 0.292 | 3.229 | 3.750 | 0.021 | 0.163 | 0.074 |
| A3+A1 | da_men | 4.000 | 13.000 | 5.000 | 0.385 | 2.000 | 0.083 | 3.625 | 2.788 | -0.167 | 0.721 | 0.751 |
| A3+A1 | da_women | 4.000 | 13.000 | 5.000 | 0.385 | 2.000 | 0.083 | 3.625 | 2.788 | -0.167 | 0.721 | 0.751 |
| A3+A1 | hungarian | 4.000 | 13.000 | 3.000 | 0.231 | 12.000 | 0.333 | 3.167 | 3.904 | -0.042 | 0.163 | -0.033 |
| A4 | da_men | 4.000 | 13.000 | 1.000 | 0.077 | 7.000 | 0.208 | 3.208 | 3.712 | 0.000 | -0.395 | 0.038 |
| A4 | da_women | 4.000 | 13.000 | 1.000 | 0.077 | 7.000 | 0.208 | 3.208 | 3.712 | 0.000 | -0.395 | 0.038 |
| A4 | hungarian | 4.000 | 13.000 | 2.000 | 0.154 | 2.000 | 0.083 | 3.250 | 3.269 | -0.042 | -0.116 | 0.110 |
| oracle | da_men | 4.000 | 5.000 | 5.000 | 1.000 | 0.000 | 0.000 | 1.583 | 2.100 | 0.000 | 0.721 | -2.739 |
| oracle | da_women | 4.000 | 5.000 | 5.000 | 1.000 | 0.000 | 0.000 | 1.562 | 2.100 | 0.021 | 0.721 | -2.775 |
| oracle | hungarian | 4.000 | 13.000 | 6.000 | 0.462 | 5.000 | 0.146 | 3.771 | 2.731 | -0.188 | 1.000 | 1.000 |
| random | da_men | 4.000 | 13.000 | 2.415 | 0.186 | 8.065 | 0.226 | 3.186 | 3.660 | 0.022 | 0.000 | 0.000 |
| random | da_women | 4.000 | 13.000 | 2.415 | 0.186 | 8.065 | 0.226 | 3.186 | 3.660 | 0.022 | 0.000 | 0.000 |
| random | hungarian | 4.000 | 13.000 | 2.415 | 0.186 | 8.065 | 0.226 | 3.186 | 3.660 | 0.022 | 0.000 | 0.000 |

## Contrasts (sum over waves, 95% CI by resampling waves)

Negative d_blocking and positive d_true_matches favour the first source.

| contrast | method | d_blocking | d_blocking_lo | d_blocking_hi | d_true_matches | d_true_matches_lo | d_true_matches_hi |
|---|---|---|---|---|---|---|---|
| A3+A1 - A1 | hungarian | 2.000 | -7.000 | 10.000 | 2.000 | 0.000 | 4.000 |
| A3+A1 - A1 | da_men | -8.000 | -14.000 | -2.000 | 2.000 | 0.000 | 4.000 |
| A3+A1 - A1 | da_women | -8.000 | -14.000 | -2.000 | 2.000 | 0.000 | 4.000 |
| A1 - A0 | hungarian | 4.000 | 0.000 | 12.000 | -2.000 | -4.000 | 0.000 |
| A1 - A0 | da_men | 7.000 | 2.000 | 13.000 | -1.000 | -4.000 | 2.000 |
| A1 - A0 | da_women | 7.000 | 2.000 | 13.000 | -1.000 | -4.000 | 2.000 |
| A2a - A0 | hungarian | -1.000 | -3.000 | 0.000 | 1.000 | 0.000 | 3.000 |
| A2a - A0 | da_men | 1.000 | 0.000 | 3.000 | -1.000 | -3.000 | 0.000 |
| A2a - A0 | da_women | 1.000 | 0.000 | 3.000 | -1.000 | -3.000 | 0.000 |
| A2b - A0 | hungarian | 1.000 | 0.000 | 3.000 | 0.000 | 0.000 | 0.000 |
| A2b - A0 | da_men | 1.000 | 0.000 | 3.000 | -1.000 | -3.000 | 0.000 |
| A2b - A0 | da_women | 2.000 | 0.000 | 6.000 | -1.000 | -3.000 | 0.000 |
| A3 - A0 | hungarian | 4.000 | -6.000 | 20.000 | 0.000 | -3.000 | 3.000 |
| A3 - A0 | da_men | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 3.000 |
| A3 - A0 | da_women | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 3.000 |
| A4 - A0 | hungarian | -4.000 | -9.000 | 0.000 | -1.000 | -3.000 | 0.000 |
| A4 - A0 | da_men | 4.000 | -2.000 | 12.000 | -3.000 | -4.000 | -1.000 |
| A4 - A0 | da_women | 4.000 | -2.000 | 12.000 | -3.000 | -4.000 | -1.000 |
| A3+A1 - A0 | hungarian | 6.000 | -7.000 | 21.000 | 0.000 | -3.000 | 3.000 |
| A3+A1 - A0 | da_men | -1.000 | -3.000 | 0.000 | 1.000 | -3.000 | 6.000 |
| A3+A1 - A0 | da_women | -1.000 | -3.000 | 0.000 | 1.000 | -3.000 | 6.000 |
| A0 - random | hungarian | -2.065 | -12.620 | 5.265 | 0.585 | -0.670 | 1.840 |
| A0 - random | da_men | -5.065 | -13.445 | -0.420 | 1.585 | 0.540 | 2.410 |
| A0 - random | da_women | -5.065 | -13.445 | -0.420 | 1.585 | 0.540 | 2.410 |
