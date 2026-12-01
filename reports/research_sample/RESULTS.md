# Research results (PRELIMINARY: bundled Aug-Nov 2026 sample)

> **PRELIMINARY: bundled Aug-Nov 2026 sample.** Small sample: read the numbers as a demonstration of the method, not as findings. Run `fetch-research` for the full 2025–2026 data.

Data: 72 Kalshi and 1,096 Polymarket markets closing 2025-04-10 to 2026-11-18; 12 same-event pairs with prices on both venues; 20 CPI releases and FOMC decisions in the calendar.

## Study 1: who moves first?

For each event both venues price, the two prices are cointegrated with known vector (1, −1). A VECM on hourly bars gives Kalshi's Gonzalo-Granger component share (CS) and Hasbrouck information share (IS, reported as the midpoint of its two Cholesky orderings); 1 means Kalshi leads, 0 means Polymarket leads.

- Pairs: 12; leadership identified in 11 (CS in [0, 1] and at least one error-correction coefficient with |t| > 2).
- Median Kalshi CS: **0.52** (bootstrap 95% CI 0.30 to 0.76); median IS midpoint 0.69 (0.31 to 0.90).
- Granger tests at 5%: Polymarket → Kalshi significant in 5 pairs, Kalshi → Polymarket in 6.
- Median gap half-life: 5.4 hours.

| pid | bars | cs_k | is_k_low | is_k_high | t_alpha_k | t_alpha_p | gap_half_life_h | identified |
|---|---|---|---|---|---|---|---|---|
| cpi_yoy:us:2026-09 direct >=40 | 324 | 0.889 | 0.737 | 0.951 | -2.097 | 8.096 | 2.244 | True |
| cpi_yoy:us:2026-09 ladder =31 | 360 | 0.296 | 0.346 | 0.573 | -3.226 | 2.904 | 4.955 | True |
| cpi_yoy:us:2026-09 ladder =32 | 387 | 0.571 | 0.805 | 0.828 | -1.310 | 2.838 | 13.738 | True |
| cpi_yoy:us:2026-09 ladder =33 | 564 | 0.081 | 0.039 | 0.058 | -4.582 | 0.927 | 6.233 | True |
| cpi_yoy:us:2026-09 ladder =34 | 760 | 0.273 | 0.233 | 0.345 | -3.375 | 2.013 | 11.610 | True |
| cpi_yoy:us:2026-09 ladder =35 | 786 | 0.523 | 0.655 | 0.734 | -3.383 | 4.934 | 5.406 | True |
| cpi_yoy:us:2026-09 ladder =36 | 782 | 0.334 | 0.259 | 0.362 | -4.050 | 2.580 | 3.973 | True |
| cpi_yoy:us:2026-09 ladder =37 | 780 | 0.719 | 0.919 | 0.930 | -2.716 | 9.827 | 5.355 | True |
| cpi_yoy:us:2026-09 ladder =38 | 712 | 0.764 | 0.898 | 0.903 | -3.530 | 10.735 | 5.611 | True |
| cpi_yoy:us:2026-09 ladder =39 | 320 | 0.902 | 0.982 | 0.996 | -1.007 | 7.418 | 5.052 | True |
| fed_decision:us:2026-10 direct =-1 | 445 | 0.422 | 0.205 | 0.417 | -2.632 | 1.560 | 10.141 | True |
| fed_decision:us:2026-10 direct =1 | 1437 | -0.393 | 0.029 | 0.643 | -4.245 | -1.215 | 5.101 | False |

![Price-discovery shares](figures/study1_shares.png)

Event study (hourly bars): 6 pair-events across 3 releases. First to price half the final move: Polymarket in 3, Kalshi in 2, same bar in 1.

| hours | Kalshi share | Polymarket share | mean |gap| ¢ | n |
|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 4.233 | 6 |
| 1 | 0.381 | 0.769 | 2.992 | 6 |
| 2 | 0.397 | 0.729 | 4.475 | 6 |
| 5 | 0.632 | 0.712 | 3.800 | 6 |
| 10 | 0.851 | 0.646 | 4.183 | 6 |
| 24 | 1.040 | 0.960 | 2.375 | 6 |

![Absorption](figures/study1_absorption_1h.png)

## Study 2: why do gaps persist?

The cost band is what it costs to trade the gap: Kalshi's half-spread, an assumed 1¢ Polymarket half-spread and Kalshi's taker fee 0.07·P(1−P). Gaps inside the band are not worth trading, so theory says they should linger; gaps outside should be traded away quickly.

| indicator | pair_hours | pairs | median_abs_gap_c | median_band_c | share_outside_band |
|---|---|---|---|---|---|
| cpi_yoy | 5964 | 10 | 1.70 | 3.73 | 0.18 |
| fed_decision | 1888 | 2 | 1.00 | 2.56 | 0.06 |

What predicts the size of the gap: OLS of |gap| in cents on standardised variables with indicator fixed effects, SEs clustered by pair (n = 7,506 pair-hours, 12 clusters, R² = 0.41). With few clusters the clustered SEs are themselves noisy.

| variable | coef_cents_per_sd | se | t | p |
|---|---|---|---|---|
| k_half_spread_c | 0.583 | 0.357 | 1.634 | 0.102 |
| k_fee_c | 0.165 | 0.918 | 0.180 | 0.858 |
| log_days_to_close | 0.403 | 0.212 | 1.904 | 0.057 |
| poly_log_volume | 3.839 | 1.962 | 1.957 | 0.050 |
| vol_p_24h_c | -0.218 | 0.065 | -3.373 | 0.001 |
| vol_k_24h_c | 0.253 | 0.091 | 2.775 | 0.006 |
| post_news_24h | 0.033 | 0.079 | 0.413 | 0.679 |
| extremity | -0.492 | 0.778 | -0.632 | 0.527 |

Decay inside vs outside the band (threshold AR(1), pair bootstrap):

- Inside: φ = 0.929 (95% CI 0.872 to 0.970), half-life **9.5 h** over 6,610 pair-hours.
- Outside: φ = 0.814 (95% CI 0.769 to 0.849), half-life **3.4 h** over 1,170 pair-hours.
- Share of bootstrap draws where outside gaps are NOT faster: 0.006.

![Gap decay](figures/study2_decay.png)

Out-of-sample prediction of 'a tradable gap is open next hour' (logit trained before 2026-10-04 21:36, tested after; test base rate 0.070):

- AUC, persistence only: 0.848
- AUC, features only: 0.793
- AUC, features plus persistence: 0.923

## Study 3: whose prices are better forecasts?

Every settled market scored on its own venue (different question sets, so this is each venue's calibration, not a contest). Brier CIs resample whole release families.

| venue | hours_before_close | markets | clusters | brier | brier_ci | log_loss | ece | reliability | resolution |
|---|---|---|---|---|---|---|---|---|---|
| kalshi | 1 | 21 | 5 | 0.071 | [0.010, 0.148] | 0.234 | 0.126 | 0.035 | 0.207 |
| kalshi | 24 | 20 | 5 | 0.074 | [0.028, 0.135] | 0.247 | 0.140 | 0.040 | 0.207 |
| kalshi | 72 | 19 | 5 | 0.079 | [0.029, 0.155] | 0.261 | 0.148 | 0.044 | 0.209 |
| kalshi | 168 | 22 | 5 | 0.077 | [0.043, 0.125] | 0.250 | 0.136 | 0.046 | 0.214 |
| polymarket | 1 | 2 | 1 | 0.001 | n/a (<5 releases) | 0.028 | 0.022 | 0.001 | 0.000 |
| polymarket | 24 | 27 | 6 | 0.092 | [0.055, 0.140] | 0.266 | 0.129 | 0.058 | 0.089 |
| polymarket | 72 | 27 | 6 | 0.088 | [0.052, 0.146] | 0.257 | 0.134 | 0.057 | 0.098 |
| polymarket | 168 | 27 | 6 | 0.087 | [0.062, 0.124] | 0.258 | 0.095 | 0.042 | 0.082 |

![Calibration](figures/study3_calibration.png)

Head to head on the same event at the same moment (negative difference = Kalshi more accurate):

| hours_before_close | events | clusters | brier_kalshi | brier_poly | diff_k_minus_p | diff_ci | logloss_kalshi | logloss_poly | mean_abs_disagreement_c |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 0.0020 | 0.0020 | 0.0000 | n/a (<5 releases) | 0.0460 | 0.0455 | 0.0500 |
| 24 | 9 | 2 | 0.0661 | 0.0673 | -0.0012 | n/a (<5 releases) | 0.2058 | 0.2031 | 1.4833 |
| 72 | 6 | 2 | 0.0972 | 0.0898 | 0.0075 | n/a (<5 releases) | 0.2996 | 0.2784 | 2.1833 |
| 168 | 6 | 2 | 0.1399 | 0.1310 | 0.0090 | n/a (<5 releases) | 0.4069 | 0.3880 | 1.9500 |

FedWatch benchmark: not run (no fed_futures.csv or fedwatch_manual.csv in the data folder).

## Study 4: can an LLM tell when two contracts are the same bet?

Candidates: each Kalshi market's 10 most similar Polymarket questions closing within a week: 720 pairs. They contain 10 of the 11 exactly tradable pairs in the data.

Labelled candidates: 396 (8 same, 2 opposite, 386 different), from the contract-terms parser plus any hand labels. Settlement check: 10 of 10 same/opposite labels agree with how both markets actually settled.

| method | labelled_pairs | tradable_precision | tradable_recall | tradable_f1 | accuracy_3class |
|---|---|---|---|---|---|
| text matcher | 396 | 0.077 | 0.200 | 0.111 | 0.919 |
| text matcher + risk flags | 396 | 0.000 | 0.000 | — | 0.922 |

The LLM judge has not been run on this data yet (it needs an Anthropic API key): `python -m pmarb.cli llm-judge --data <folder>`.

