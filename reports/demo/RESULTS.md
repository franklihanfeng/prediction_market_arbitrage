# Results (SYNTHETIC DEMO DATA)

> **SYNTHETIC DEMO DATA.** These numbers come from generated data and only show that the pipeline runs end to end. They are not findings about real markets.

Data: 6 Kalshi markets and 9 Polymarket binary markets, closing 2025-11-13 to 2026-01-28.

Assumptions: Kalshi taker fee 0.07·C·P·(1−P) rounded up to the cent; Polymarket fee rate 0.0; Polymarket price ± 1¢ half-spread, 3-bar trailing median; 100 contracts per trade; entry 1 bar (1h) after the gap is first seen; P&L from each venue's actual settlement.

## Summary

| Metric | Text matching (naive) |
|---|---|
| structures | 12 |
| structures_with_prices | 12 |
| structures_settled_as_planned | 10 of 12 |
| structure_hours | 12920 |
| share_hours_gross_gap | 0.0306 |
| share_hours_net_gap | 0.003 |
| structures_with_any_net_gap | 9 |
| median_net_edge_cents | -2.98 |
| episodes | 32 |
| median_episode_hours | 1.0 |
| max_episode_hours | 3.0 |
| median_peak_edge_cents | 0.18 |
| median_edge_at_entry_cents | -1.35 |
| share_entries_still_profitable | 0.1562 |
| expected_pnl_usd | -40.52 |
| realized_pnl_usd | -640.52 |
| episodes_not_settled_as_planned | 8 |
| median_hold_days | 29.1 |

## By family (text matching (naive))

| family | episodes | realized_pnl_usd |
|---|---|---|
| text | 32 | -640.52 |

## Largest five episodes

| structure | entry (UTC) | peak edge ¢ | edge at entry ¢ | realized P&L $ |
|---|---|---|---|---|
| SYN-K-3 ~ 0xsyn0003 A | 2025-11-02 21:00 | 0.07 | -2.24 | 97.76 |
| SYN-K-4 ~ 0xsyn0004 A | 2025-11-27 00:00 | 1.27 | 1.27 | 1.27 |
| SYN-K-0 ~ 0xsyn0000 B | 2025-11-04 07:00 | 0.39 | 0.39 | 0.39 |
| SYN-K-4 ~ 0xsyn0004 B | 2025-11-19 04:00 | 0.32 | 0.32 | 0.32 |
| SYN-K-4 ~ 0xsyn0004 A | 2025-12-07 08:00 | 0.16 | 0.16 | 0.16 |

## Sensitivity

Realized P&L (text matching (naive)) as the execution assumptions change.

| smoothing_bars | poly_half_spread_cents | lag_bars | share_hours_net_gap | episodes | realized_pnl_usd |
|---|---|---|---|---|---|
| 1 | 0.50 | 0 | 0.01 | 148 | -497.96 |
| 1 | 0.50 | 1 | 0.01 | 148 | -850.92 |
| 1 | 1.00 | 0 | 0.00 | 48 | -439.55 |
| 1 | 1.00 | 1 | 0.00 | 48 | -597.94 |
| 1 | 2.00 | 0 | 0.00 | 16 | -361.84 |
| 1 | 2.00 | 1 | 0.00 | 16 | -460.42 |
| 3 | 0.50 | 0 | 0.01 | 101 | -767.68 |
| 3 | 0.50 | 1 | 0.01 | 101 | -916.20 |
| 3 | 1.00 | 0 | 0.00 | 32 | -592.11 |
| 3 | 1.00 | 1 | 0.00 | 32 | -640.52 |
| 3 | 2.00 | 0 | 0.00 | 1 | 0.27 |
| 3 | 2.00 | 1 | 0.00 | 1 | 0.17 |

## Charts

![Edge histogram](figures/edge_histogram.png)

![Example structure](figures/example_structure.png)

![Episode durations](figures/episode_durations.png)

![Sensitivity](figures/sensitivity.png)

## Text matches that settled differently

Pairs the naive matcher treated as the same bet, where the two legs did not pay $1 together.

| kalshi_question | poly_question |
|---|---|
| CPI year-over-year in Nov 2025? — Above 2.9% | November 2025 CPI inflation above 2.9%? |

