# Results

Data: 72 Kalshi markets and 1096 Polymarket binary markets, closing 2025-04-10 to 2026-11-18.

Assumptions: Kalshi taker fee 0.07·C·P·(1−P) rounded up to the cent; Polymarket fee rate 0.0; Polymarket price ± 1¢ half-spread, 3-bar trailing median; 100 contracts per trade; entry 1 bar (1h) after the gap is first seen; P&L from each venue's actual settlement.

## Summary

| Metric | Contract-terms matching | Text matching (naive) |
|---|---|---|
| structures | 68 | 54 |
| structures_with_prices | 24 | 54 |
| structures_settled_as_planned | 68 of 68 | 22 of 54 |
| structure_hours | 15453 | 35520 |
| share_hours_gross_gap | 0.1383 | 0.4564 |
| share_hours_net_gap | 0.0812 | 0.4468 |
| structures_with_any_net_gap | 22 | 36 |
| median_net_edge_cents | -2.88 | -1.24 |
| episodes | 200 | 302 |
| median_episode_hours | 3.0 | 8.0 |
| max_episode_hours | 89.0 | 787.0 |
| median_peak_edge_cents | 1.44 | 7.3 |
| median_edge_at_entry_cents | 0.27 | 3.5 |
| share_entries_still_profitable | 0.655 | 0.8411 |
| expected_pnl_usd | 65.2 | 8520.08 |
| realized_pnl_usd | 65.2 | -979.92 |
| episodes_not_settled_as_planned | 0 | 173 |
| median_hold_days | 22.9 | 21.3 |

## By family (contract-terms matching)

| family | episodes | realized_pnl_usd |
|---|---|---|
| cpi_yoy | 176 | 87.31 |
| fed_decision | 24 | -22.11 |

## Largest five episodes

| structure | entry (UTC) | peak edge ¢ | edge at entry ¢ | realized P&L $ |
|---|---|---|---|---|
| cpi_yoy:us:2026-09 ladder =38 A | 2026-09-11 19:00 | 18.37 | 15.89 | 15.89 |
| cpi_yoy:us:2026-09 direct >=40 A | 2026-09-19 19:00 | 27.61 | 15.01 | 15.01 |
| cpi_yoy:us:2026-09 ladder =33 A | 2026-09-11 19:00 | 26.82 | 8.82 | 8.82 |
| cpi_yoy:us:2026-09 ladder =35 A | 2026-09-14 14:00 | 8.47 | 6.47 | 6.47 |
| cpi_yoy:us:2026-09 direct >=40 A | 2026-09-11 19:00 | 22.79 | 6.29 | 6.29 |

## Sensitivity

Realized P&L (contract-terms matching) as the execution assumptions change.

| smoothing_bars | poly_half_spread_cents | lag_bars | share_hours_net_gap | episodes | realized_pnl_usd |
|---|---|---|---|---|---|
| 1 | 0.50 | 0 | 0.10 | 260 | 374.13 |
| 1 | 0.50 | 1 | 0.10 | 260 | 191.63 |
| 1 | 1.00 | 0 | 0.08 | 204 | 346.94 |
| 1 | 1.00 | 1 | 0.08 | 204 | 173.36 |
| 1 | 2.00 | 0 | 0.05 | 155 | 311.09 |
| 1 | 2.00 | 1 | 0.05 | 155 | 109.98 |
| 3 | 0.50 | 0 | 0.10 | 259 | 431.35 |
| 3 | 0.50 | 1 | 0.10 | 259 | 76.49 |
| 3 | 1.00 | 0 | 0.08 | 200 | 380.67 |
| 3 | 1.00 | 1 | 0.08 | 200 | 65.20 |
| 3 | 2.00 | 0 | 0.05 | 150 | 308.29 |
| 3 | 2.00 | 1 | 0.05 | 150 | 13.88 |

## Charts

![Edge histogram](figures/edge_histogram.png)

![Example structure](figures/example_structure.png)

![Episode durations](figures/episode_durations.png)

![Sensitivity](figures/sensitivity.png)

## Text matches that settled differently

Pairs the naive matcher treated as the same bet, where the two legs did not pay $1 together.

| kalshi_question | poly_question |
|---|---|
| Will the rate of CPI inflation be above 3.6% for the year ending in September 2026? — Above 3.6% | Will annual inflation be 3.6% in September? |
| Will the rate of CPI inflation be above 3.7% for the year ending in September 2026? — Above 3.7% | Will annual inflation be 3.7% in September? |
| Will CPI rise more than 0.2% in September 2026? — Above 0.2% | Will Core CPI MoM be 0.2% in September? |
| Will CPI rise more than 0.4% in September 2026? — Above 0.4% | Will Core CPI MoM be 0.4% in September? |
| Will CPI rise more than -0.1% in September 2026? — Above -0.1% | Will Core CPI MoM be 0.1% in September? |
| Will the rate of CPI inflation be above 3.2% for the year ending in September 2026? — Above 3.2% | Will annual inflation be 3.2% in September? |
| Will the rate of CPI inflation be above 3.3% for the year ending in September 2026? — Above 3.3% | Will annual inflation be 3.3% in September? |
| Will the rate of CPI inflation be above 3.4% for the year ending in September 2026? — Above 3.4% | Will annual inflation be 3.4% in September? |
| Will CPI rise more than 0.5% in September 2026? — Above 0.5% | Will Core CPI MoM be 0.5% in September? |
| Will CPI rise more than 0.2% in October 2026? — Above 0.2% | Will Core CPI MoM be 0.2% in October? |
| Will the rate of CPI inflation be above 3.1% for the year ending in September 2026? — Above 3.1% | Will annual inflation be 3.1% in September? |
| Will CPI rise more than -0.1% in October 2026? — Above -0.1% | Will Core CPI MoM be 0.1% in October? |
| Will the rate of CPI inflation be above 3.5% for the year ending in September 2026? — Above 3.5% | Will annual inflation be 3.5% in September? |
| Will the rate of CPI inflation be above 3.0% for the year ending in September 2026? — Above 3.0% | Will annual inflation be 3.0% in September? |
| Will **real GDP** increase by more than 2.5% in Q3 2026? — Above 2.5% | Will US GDP growth in Q3 2026 be between 2.5% and 3.0%? |

