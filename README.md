# Kalshi vs Polymarket: is cross-venue prediction-market arbitrage real?

Kalshi and Polymarket often list the same question (a Fed decision, a CPI print, a recession
call). If YES on one venue plus NO on the other costs less than $1, the pair pays $1 whatever
happens: a locked-in profit. This repo measures how often that actually happens **after
fees, at quoted prices, with realistic execution delay**, and what goes wrong when two
"identical" markets settle differently.

```
fetch (public APIs) -> match markets -> fee-adjusted spreads -> episode backtest -> report
```

> **Status.** The full pipeline, tests and a synthetic end-to-end demo are done. The live
> data pull has to be run from a normal internet connection (`make fetch`); it was written
> against the public API docs but has not been run against the live APIs yet, because they
> were unreachable from the machine this was built on. The numbers under
> [Demo results](#demo-results-synthetic-data) come from **generated data** and are there to
> show the method, not to make claims about real markets. Run the live pipeline and the
> real results land in `reports/live/RESULTS.md`.

## Method

### 1. Data (no API keys, no paid data)

| Venue | Endpoint | What it gives |
|---|---|---|
| Kalshi | `GET /trade-api/v2/markets?series_ticker=…&status=settled` | market metadata, rules, result |
| Kalshi | `GET /series/{s}/markets/{t}/candlesticks` (falls back to `/historical/markets/{t}/candlesticks` for older markets) | hourly **bid, ask** and last price |
| Polymarket | Gamma `GET /markets?closed=true&end_date_min=…` | question, rules, YES/NO token ids, result |
| Polymarket | CLOB `GET /prices-history?market={token}&fidelity=60` | hourly price (**no bid/ask**) |

Every response is cached as JSON under `data/raw/`, so reruns are offline and polite to the
APIs. Both venues are normalised into one `markets` table and one `quotes` table
(`src/pmarb/schema.py`).

### 2. Matching markets that resolve on the same outcome

This is the hard part. `src/pmarb/matching.py` combines:

- **Rule-based keys.** Each question is reduced to *(topic, direction, threshold)*:
  "Cut 25bps" and "decreases interest rates by 25 bps" both become `(fed, cut, 0.25)`;
  a "50+ bps" market does not match. Years and dates are stripped before numbers are read.
- **Text similarity.** Venue phrasing is mapped to one vocabulary (FOMC → fed, decrease →
  cut, Dec → December), then compared with character n-gram TF-IDF cosine similarity.
- **Date check.** Resolution times must be within 3 days.
- **One-to-one assignment**, greedily by score.

Every pair gets **resolution-risk flags**, because tiny wording differences are often the real
reason prices differ:

| Flag | Meaning |
|---|---|
| `close_gap_Nh` | the two markets close more than 24h apart |
| `threshold_inclusivity_differs` | "above 3%" vs "3% or more" |
| `resolution_source_differs` | e.g. NBER vs "two negative GDP quarters" |
| `rounding_rule_differs` | unrounded vs rounded to one decimal |
| `has_50_50_clause` | one side can resolve 50/50 |
| `RESOLVED_DIFFERENTLY` | after the fact: the venues settled opposite ways |

Matches are candidates for review, not ground truth. Override them in
`data/matches_manual.csv` (`kalshi_id,poly_id,action` with `add` or `drop`).

### 3. Spreads that count

For a matched pair there are two locked-in trades:

- **A:** buy YES on Kalshi at its ask + buy NO on Polymarket at (1 − YES bid)
- **B:** buy NO on Kalshi at (1 − YES bid) + buy YES on Polymarket at its ask

`net edge = $1 − leg prices − fees per contract`. A gap counts only when net edge > 0.

- **Kalshi fee:** `ceil_to_cent(0.07 × contracts × P × (1 − P))` per order (configurable; some
  series use 0.035).
- **Polymarket fee:** 0 by default, with a configurable taker rate for markets that charge one.
- **Polymarket bid/ask:** the public history has one price, so the backtest assumes you pay
  a half-spread of 1¢ above it. This is the single most important assumption; change it in
  `src/pmarb/config.py`.

### 4. Backtest

`src/pmarb/backtest.py` turns hourly spreads into **episodes** (consecutive profitable hours)
and, for each one, records duration, peak edge, the edge you would actually get trading
**one hour after** the signal, size (100 contracts, since historical depth is not public),
days of capital lock-up until resolution, annualised return, and **realised P&L using how
each venue really settled**. That last column is where resolution risk shows up: if the
venues disagree, the "arbitrage" either pays $2 or $0.

## Demo results (synthetic data)

`make demo` generates six matched pairs that share a latent probability, with Polymarket
lagging by a few hours, occasional price shocks, and one CPI pair whose rounding rules make
the venues settle differently. **This is generated data.** It shows what the outputs look
like and that the logic behaves sensibly.

| Metric (synthetic) | Value |
|---|---|
| Pairs matched (of 6, with 3 decoys rejected) | 6 |
| Hours where YES + NO < $1 before fees | 6.6% |
| Hours where it is still < $1 after fees | 0.8% |
| Profitable episodes | 48, median length 1 hour |
| Trades still profitable one hour after the signal | 6% |
| Expected P&L (100 contracts per episode) | −$98 |
| Realised P&L including the pair that settled differently | −$598 |

What the demo illustrates, and what to test on real data:

1. **Fees remove most gross gaps.** Kalshi's fee is largest near 50¢, exactly where most of
   the trading is.
2. **Gaps are short.** A strategy that reacts an hour late mostly arrives after the gap closed.
3. **Resolution risk dominates.** One rounding-rule mismatch costs more than all the small
   gaps earn.

![Edge before and after fees](reports/demo/figures/edge_histogram.png)
![Example pair](reports/demo/figures/example_pair.png)
![Episode durations](reports/demo/figures/episode_durations.png)

Full synthetic report: [`reports/demo/RESULTS.md`](reports/demo/RESULTS.md).

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make test      # 24 tests, offline
make demo      # whole pipeline on the synthetic sample, offline

# Live data (public endpoints, no keys). Pulls markets closing in the window,
# matches them, then downloads 60 days of hourly prices for each matched pair.
PYTHONPATH=src python -m pmarb.cli fetch --start 2025-01-01
make report    # -> reports/live/RESULTS.md and reports/live/figures/
```

Tune the series and keywords in `src/pmarb/config.py` (`MatchConfig`), and fees and
execution assumptions in `FeeConfig` and `BacktestConfig`. After a first live run, review
`data/processed/matches.csv` and add overrides before trusting the results.

## Limitations

- **No historical Polymarket order book.** Spreads on Polymarket are assumed, not observed.
  Kalshi bid/ask are observed hourly closes, which can miss intra-hour moves.
- **Size.** Depth is not in the public history, so 100 contracts per trade is an assumption;
  real gaps may only be fillable for a few contracts.
- **Execution.** Two venues, two legs, no atomic fill: one leg can fill and the other can move.
- **Capital and cash costs.** Money is locked until resolution (weeks), and moving funds
  between a US-regulated exchange and an on-chain venue has costs and delays not modelled
  here except as an optional fixed cost.
- **Access.** Eligibility for each venue depends on where you live; this is research, not a
  trading system.
- **Matching errors.** Automated matching will miss some pairs and propose some wrong ones;
  the flags help but do not replace reading both rule sets.
- **Fee schedules change.** Check both venues' current fee pages before drawing conclusions.

## Repository layout

```
src/pmarb/
  config.py      every assumption in one place
  http.py        cached, rate-limited HTTP client
  kalshi.py      Kalshi markets + candlesticks
  polymarket.py  Gamma markets + CLOB price history
  schema.py      common markets/quotes tables
  matching.py    rule keys + TF-IDF matching + resolution-risk flags
  fees.py        venue fee models
  spreads.py     fee-adjusted locked-in edge per bar
  backtest.py    episodes, execution lag, realised P&L, summary
  plots.py       charts
  synthetic.py   generated demo data (clearly labelled)
  cli.py         fetch | match | backtest | report | demo
tests/           unit tests with hand-written fixtures in the documented API shapes
data/sample/synthetic/  bundled demo data
reports/demo/    demo outputs and figures
```

## Disclaimer

Educational research only. Not investment advice.
