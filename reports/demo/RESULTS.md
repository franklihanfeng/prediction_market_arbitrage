# Results (SYNTHETIC DEMO DATA)

> **SYNTHETIC DEMO DATA.** These numbers come from generated data and only show that the pipeline runs end to end. They are not findings about real markets.

Assumptions: Kalshi taker fee 0.070·C·P·(1−P) rounded up to the cent, Polymarket fee rate 0.0, Polymarket half-spread 0.01, 100 contracts per trade, execution 1 bar (1h) after the signal.

## Summary

| Metric | Value |
|---|---|
| pairs_with_data | 6 |
| bars | 6480 |
| share_bars_gross_gap | 0.0659 |
| share_bars_net_gap | 0.008 |
| pairs_with_any_net_gap | 6 |
| episodes | 48 |
| median_episode_hours | 1.0 |
| mean_episode_hours | 1.08 |
| median_max_edge_cents | 0.45 |
| median_entry_edge_cents | -2.16 |
| share_entries_still_profitable | 0.0625 |
| expected_pnl_usd | -97.94 |
| realized_pnl_usd | -597.94 |
| episodes_resolved_differently | 7 |
| median_hold_days | 21.8 |

## Matched pairs

| Kalshi | Polymarket | Text score | Flags |
|---|---|---|---|
| US recession in 2025? | US recession in 2025? | 1.0 | resolution_source_differs |
| CPI year-over-year in Nov 2025? — Above 2.9% | November 2025 CPI inflation above 2.9%? | 0.907 | rounding_rule_differs;RESOLVED_DIFFERENTLY |
| CPI year-over-year in Oct 2025? — Above 3.0% | October 2025 CPI inflation above 3.0%? | 0.906 | rounding_rule_differs |
| Fed decision in Jan 2026? — Hold | No change in Fed interest rates after January 2026 meeting? | 0.859 | — |
| Fed decision in Dec 2025? — Cut 25bps | Fed decreases interest rates by 25 bps after December 2025 meeting? | 0.821 | — |
| Fed decision in Dec 2025? — Hold | No change in Fed interest rates after December 2025 meeting? | 0.785 | — |

## Charts

![Edge histogram](figures/edge_histogram.png)

![Example pair](figures/example_pair.png)

![Episode durations](figures/episode_durations.png)

## Per pair

kalshi_id   poly_id  episodes  hours  median_entry_edge  realized_pnl  resolved_same
  SYN-K-0 0xsyn0000         6    7.0           -0.02780        -11.54           True
  SYN-K-1 0xsyn0001        10   10.0           -0.02255        -25.31           True
  SYN-K-2 0xsyn0002         2    2.0           -0.03505         -7.01           True
  SYN-K-3 0xsyn0003         7    7.0           -0.02400       -515.23          False
  SYN-K-4 0xsyn0004        17   20.0           -0.01030        -24.22           True
  SYN-K-5 0xsyn0005         6    6.0           -0.02550        -14.63           True
