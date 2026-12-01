# Kalshi vs Polymarket: is cross-venue prediction-market arbitrage real?

Kalshi and Polymarket list many of the same questions: Fed decisions, CPI prints, GDP. If a
set of positions across the two venues pays the same amount whatever happens, and costs less
than that today, it is a locked-in profit. This repo measures how often that really happens
**after fees, at quoted prices, with a realistic execution delay**, using each venue's
**actual settlement** to score the trades.

```
fetch (public APIs) -> parse contract terms -> build locked-in trades -> fee-adjusted costs
                    -> episode backtest -> report
```

## The answer, on real data

Data: every settled Kalshi market in the Fed, CPI and GDP series that closed between
Oct 14 and Nov 10, 2026 (72 markets), 1,096 Polymarket binary markets on the same topics, and
hourly prices for up to 60 days before each close. Full numbers:
[`reports/live/RESULTS.md`](reports/live/RESULTS.md).

**1. Matching markets by their wording finds an "arbitrage" that loses money.**
A text-similarity matcher found 27 Kalshi–Polymarket pairs. Treating each pair as the same bet shows a
gap in 45% of hours and **$8,520 of expected profit**. Scored against how the markets
actually settled, the same trades **lost $980**: only 22 of the 54 trades paid out as
planned. The pairs looked alike but were different contracts:

| Kalshi | Polymarket | Why it isn't the same bet |
|---|---|---|
| CPI YoY **above** 3.6% | annual inflation **be** 3.6% | a threshold vs one exact bracket |
| CPI MoM above 0.2% | **Core** CPI MoM be 0.2% | headline vs core inflation |
| real GDP more than 2.5% | GDP **between 2.5% and 3.0%** | a threshold vs a bracket, offset by 0.1 |

**2. Matching on contract terms fixes the risk but leaves very little edge.**
`contracts.py` turns every question into *(indicator, region, period, outcome interval)*, and
`structures.py` combines a Kalshi threshold ladder with Polymarket brackets only where the
payouts line up exactly (checked by enumerating every outcome). That gives 68 locked-in
trades, and **all 68 settled exactly as planned**. 24 of them had prices for every leg:

| Metric (1¢ Polymarket half-spread, 3-hour median filter, fill 1 hour later) | Value |
|---|---|
| Structure-hours with a gap before fees | 13.8% |
| Structure-hours with a gap **after fees** | **8.1%** |
| Profitable episodes | 200 |
| Median episode length | **3 hours** (longest 89) |
| Median peak edge | 1.44¢ per $1 |
| Median edge when you actually trade, 1 hour later | **0.27¢** |
| Entries already unprofitable by then | 34.5% |
| Realized P&L, 100 contracts per episode | **$65** |
| Median time the money is locked up | 23 days |

**3. Most of that $65 is probably not real.** $52 of it comes from five episodes in thin
September CPI brackets, where a Polymarket price sat far from Kalshi's for a few hours. The
public Polymarket history is a single price with no order book, so there is no way to know
whether anyone could have bought at it.

**4. The result depends on assumptions the public data can't confirm.** The same 24 trades
earn anything from $14 to $431 depending on the Polymarket spread, whether you filter
one-hour price spikes, and whether you fill in the same hour or the next:

![Sensitivity](reports/live/figures/sensitivity.png)

**Conclusion.** Small, short gaps between equivalent Kalshi and Polymarket contracts do exist
after fees, but in this sample they are worth well under a cent per dollar by the time you
can trade, last a few hours, and tie up capital for weeks. The bigger effect is the opposite
one: most apparent cross-venue arbitrage comes from treating different contracts as the
same, and it loses money at settlement.

![Edge before and after fees](reports/live/figures/edge_histogram.png)
![Example locked-in trade](reports/live/figures/example_structure.png)
![Episode durations](reports/live/figures/episode_durations.png)

## Method

### 1. Data (no API keys, no paid data)

| Venue | Endpoint | What it gives |
|---|---|---|
| Kalshi | `GET /trade-api/v2/markets?series_ticker=…&status=settled` | market metadata, rules, result |
| Kalshi | `GET /series/{s}/markets/{t}/candlesticks` (falls back to `/historical/markets/{t}/candlesticks`) | hourly **bid, ask** and last price |
| Polymarket | Gamma `GET /tags`, `GET /markets?closed=true&tag_id=…&end_date_min=…` | question, rules, YES/NO token ids, result |
| Polymarket | CLOB `GET /prices-history?market={token}&fidelity=60` | hourly price (**no bid/ask**) |

Every response is cached as JSON under `data/raw/`. Gamma stops paging after an offset of
about 2,000, so the fetcher pulls by topic tag and splits date windows until each fits.
Both venues are normalised into one `markets` table and one `quotes` table (`schema.py`).

### 2. Contract terms, not wording

Each market becomes a contract: a **family** (what is measured) and an **outcome interval**
in ticks of the published number.

| | Family | Interval |
|---|---|---|
| Kalshi `KXCPIYOY-26SEP-T3.7` "above 3.7%" | `cpi_yoy / us / 2026-09` | ticks [38, ∞) |
| Polymarket "annual inflation be 3.7% in September" | `cpi_yoy / us / 2026-09` | [37, 37] |
| Polymarket "4.0% or more" | `cpi_yoy / us / 2026-09` | [40, ∞) |
| Kalshi Fed "Cut 25bps" / Polymarket "decreases by 25 bps" | `fed_decision / us / 2026-10` | [−1, −1] |

Headline and core CPI, month-on-month and year-on-year, and other countries are different
families, so they never combine. Three trade shapes pay a fixed amount in every outcome:

- **direct**: same interval on both venues. YES on one + NO on the other pays $1.
- **complement**: Polymarket is exactly "not Kalshi". YES + YES (or NO + NO) pays $1.
- **ladder**: a Polymarket bracket [a, b] against Kalshi "above a−1" and "above b".
  NO bracket + YES "above a−1" + NO "above b" pays $2; the mirror trade pays $1.

`build_structures` asserts the payout of every trade over every possible outcome. Notes are
attached where a contract relies on an assumption (for example "50+ bps assumes 25bp steps").

The old text matcher (`matching.py`: TF-IDF on normalised wording, keyword keys, a date
check and resolution-risk flags) is kept as the **naive baseline** shown above.

### 3. Costs that count

`net edge = payout − ask price of every leg − fees`, per bar.

- **Kalshi**: YES at the hourly ask, NO at 1 − bid; an empty side of the book is not
  tradable. Taker fee `ceil_to_cent(0.07 × contracts × P × (1 − P))` per order.
- **Polymarket**: the public history has one price, so buying either side costs that price
  plus a 1¢ half-spread. A 3-hour trailing median removes single-hour spikes (0.03 → 0.31 →
  0.03) using past data only. Fee 0 by default, configurable.
- Timestamps are rounded to the minute before hourly bars are built, because Polymarket
  samples arrive seconds after the hour; without that they land an hour late and create fake
  gaps around data releases.

### 4. Backtest

`backtest.py` turns hourly net edges into **episodes** (consecutive profitable hours) and for
each records length, peak edge, the edge you get trading **one bar after** the signal, 100
contracts, days until resolution, and **realized P&L from what each leg actually paid**.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

make test      # 38 tests, offline
make sample    # rerun the analysis on the bundled real data -> reports/live/
make fetch     # pull fresh data from the public APIs (no keys), then:
make report    # -> reports/live/RESULTS.md and figures
make demo      # pipeline check on generated SYNTHETIC data -> reports/demo/
```

On Windows without `make`: `$env:PYTHONPATH="src"; python -m pmarb.cli fetch` (then
`report`). Series, keywords, fees and execution assumptions are all in
`src/pmarb/config.py`.

## Limitations

- **One month of Kalshi settlements.** The settled-markets listing only returned markets that
  closed Oct 14 to Nov 10, 2026, so this covers one Fed meeting and two CPI releases. A
  longer study needs Kalshi's historical endpoints.
- **Missing legs.** 44 of the 68 contract-terms trades (monthly CPI, Fed hold and 50bp+, one
  GDP pair) had no prices in this sample because the fetch predates the contract-terms
  matcher. `make fetch` now downloads prices for every leg.
- **No Polymarket order book.** Its spread is assumed, not observed; Kalshi bid/ask are hourly
  closes and can miss intra-hour moves.
- **Size.** Depth is not public, so 100 contracts per trade is an assumption.
- **Execution.** Two or three legs on two venues with no atomic fill.
- **Grids that don't line up.** Polymarket GDP brackets sit 0.1 point off Kalshi's
  thresholds, so no exact GDP trade exists even when the questions look identical.
- **Parsing is rule-based.** `contracts.py` reads the question (and the start of the rules
  for the country). New wording on either venue needs a new rule; markets it can't read are
  skipped, never guessed. A human should still read both rule sets before trading.
- **Access and cash.** Eligibility depends on where you live, and moving money between a
  US-regulated exchange and an on-chain venue has costs and delays not modelled here.
- **Fee schedules change.** Check both venues' current fee pages before reusing the numbers.

## Repository layout

```
src/pmarb/
  config.py       every assumption in one place
  http.py         cached, rate-limited HTTP client
  kalshi.py       Kalshi markets + candlesticks
  polymarket.py   Gamma markets (tags, window splitting) + CLOB price history
  schema.py       common markets/quotes tables
  contracts.py    question -> (family, outcome interval)
  structures.py   direct / complement / ladder trades, payout checks, per-bar costs
  matching.py     naive text matcher + resolution-risk flags (baseline)
  fees.py         venue fee models
  backtest.py     episodes, execution lag, realized P&L, summary
  plots.py        charts
  synthetic.py    generated demo data (clearly labelled)
  cli.py          fetch | match | report | demo
tests/            unit tests with fixtures in the documented API shapes
data/sample/live/       real data fetched Nov 2026 (markets, text matches, hourly quotes)
data/sample/synthetic/  generated demo data
reports/live/     real results and figures
reports/demo/     synthetic pipeline check
```

## Disclaimer

Educational research only. Not investment advice.
