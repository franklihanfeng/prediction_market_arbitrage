# Kalshi vs Polymarket: arbitrage, price discovery and forecast accuracy

Kalshi (a US-regulated exchange) and Polymarket (an on-chain venue) often list the same
question: will the Fed cut in October, will September CPI come in at 3.7%. Two prices for one
payoff make a natural experiment. This repo uses it to ask five questions, each with code,
tests and a written result:

| | Question | Method |
|---|---|---|
| 0 | Is cross-venue arbitrage real after fees and execution delay? | Contract-terms matching, exact payout structures, episode backtest scored on actual settlement |
| 1 | Which venue prices CPI and Fed news first? | VECM with known cointegrating vector, Hasbrouck information share, Gonzalo-Granger component share, Granger tests, event study around releases |
| 2 | Why do price gaps persist (limits to arbitrage)? | Cost band from spreads and fees, threshold AR(1) with pair bootstrap, panel regression with clustered SEs, out-of-sample logit |
| 3 | Whose prices are better forecasts? | Brier score, log loss, calibration, Murphy decomposition, same-event head to head, benchmark against fed funds futures (CME FedWatch method) |
| 4 | Can an LLM tell when two contracts are really the same bet? | LLM reads both rule sets; precision and recall against labelled pairs and settlement outcomes, vs a text matcher |

**Status.** Part 0 is complete on one month of real data. Studies 1 to 4 are fully built and
tested; they currently run on the bundled sample, which covers **one CPI release and one Fed
meeting**, so their numbers below are a demonstration of the method, not findings. The full
2025–2026 data pull (`make fetch-research`) and the LLM run (`make llm-judge`, your own API
key) replace them. Full sample output:
[`reports/research_sample/RESULTS.md`](reports/research_sample/RESULTS.md).

## Part 0: is the arbitrage real?

Data: every settled Kalshi market in the Fed, CPI and GDP series that closed Oct 14 to Nov 10,
2026 (72 markets), 1,096 Polymarket binary markets on the same topics, and hourly prices for
up to 60 days before each close ([`reports/live/RESULTS.md`](reports/live/RESULTS.md)).

**Matching markets by wording finds an "arbitrage" that loses money.** A text-similarity
matcher found 27 pairs, with a gap in 45% of hours and $8,520 of expected profit. Scored
against how the markets actually settled, the same trades **lost $980**; only 22 of 54 paid
out as planned, because "CPI above 3.6%" is not "CPI be 3.6%", and headline is not core.

**Matching on contract terms removes that risk but leaves little edge.** `contracts.py` turns
each question into *(indicator, region, period, outcome interval)*; `structures.py` combines
contracts only where payouts line up in every outcome. All 68 such trades settled as planned.
For the 24 with prices on every leg:

| 1¢ Polymarket half-spread, 3-hour median filter, fill 1 hour later | Value |
|---|---|
| Structure-hours with a gap after fees | 8.1% |
| Median episode length | 3 hours |
| Median edge when you actually trade, 1 hour later | 0.27¢ per $1 |
| Realized P&L, 100 contracts per episode | $65 (anything from $14 to $431 under other assumptions) |
| Median time the money is locked up | 23 days |

So equivalent contracts do drift apart after fees, but briefly and by well under a cent by the
time you can trade. That raises the questions the studies below take up: who is right when the
two disagree, and why the gaps are not traded away.

![Sensitivity](reports/live/figures/sensitivity.png)

## Study 1: which venue moves first?

Each same-event pair gives two noisy prices of one efficient price, so their difference is
stationary with a *known* cointegrating vector (1, −1). `discovery.py` fits a VECM on hourly
bars and reports Kalshi's **Gonzalo-Granger component share** (CS = α_P / (α_P − α_K)) and
**Hasbrouck information share** (both Cholesky orderings, i.e. lower and upper bound), Granger
F tests both ways, the gap's AR(1) half-life, and an **event study**: each venue's cumulative
move, as a share of the final move, in the hours (or minutes, with minute data) after a CPI
release (8:30 ET) or FOMC statement (2:00 pm ET). Polymarket prices are used raw here; a
smoothing filter would delay one venue by construction.

Preliminary (12 pairs, 10 of them brackets of the same September 2026 CPI print):

- Leadership is split. Kalshi's median CS is 0.52 (pair bootstrap 95% CI 0.30 to 0.76) and
  differs a lot by bracket; the Fed "hike" contract is not identified (CS outside [0, 1]).
- Around releases, Polymarket repriced first in the first hour: 77% of the final move in hour
  one vs 38% on Kalshi, across 6 pair-events from 3 releases. That is far too few events, and
  hourly bars are coarse for news that lands in seconds; the minute-level data in
  `fetch-research` is what can settle it.

![Absorption](reports/research_sample/figures/study1_absorption_1h.png)

## Study 2: why do gaps persist?

Limits-to-arbitrage theory says a gap is only traded away when it exceeds the cost of
trading it. `limits.py` builds that **cost band** every hour (Kalshi half-spread + an assumed
1¢ Polymarket half-spread + Kalshi's taker fee 0.07·P(1−P)) and tests three things: whether
gaps outside the band decay faster than gaps inside it (threshold AR(1), confidence intervals
by resampling whole pairs); what predicts the size of the gap (pooled OLS with indicator fixed
effects, standard errors clustered by pair); and whether a tradable gap can be predicted
**out of sample** (logit trained on the first 60% of time, scored on the last 40%).

Preliminary, on 7,800 pair-hours: gaps outside the cost band have a half-life of **3.4
hours** (φ = 0.81, CI 0.77 to 0.85) against **9.5 hours** inside it (φ = 0.93, CI 0.87 to 0.97);
in 0.6% of bootstrap draws the outside gaps were not faster. That is the pattern the theory
predicts. Out of sample, whether a tradable gap is open next hour is predictable (AUC 0.92),
but mostly from whether one is open now (persistence alone: 0.85).

![Gap decay](reports/research_sample/figures/study2_decay.png)

## Study 3: whose prices are better forecasts?

`calibration.py` scores every settled market's price 1, 24, 72 and 168 hours before close
(Brier score, log loss, expected calibration error, Murphy decomposition). Because venues list
different questions, the fair comparison is **head to head on the same event at the same
moment**; the Brier difference gets a bootstrap that resamples whole release families (one CPI
month, one FOMC meeting), since brackets of one release are not independent. Fed decision
markets are also compared with a **fed-funds-futures benchmark** built with CME FedWatch's
published method from 30-day fed funds futures (`fedwatch.py`).

Preliminary: the head-to-head Brier scores are almost identical (24 hours out: Kalshi 0.066,
Polymarket 0.067, mean disagreement 1.5¢), but over only two release families, so no
confidence interval is reported. The futures benchmark needs `fed_futures.csv`, which the
wider fetch downloads.

## Study 4: can an LLM tell when two contracts are the same bet?

Part 0 showed the costly mistake is matching contracts that only look alike. The contract-terms
parser is exact but only reads CPI, GDP and Fed wording; the text matcher is general but can't
tell "above 3.6%" from "be 3.6%". `llm_match.py` asks an LLM to read **both full rule sets** and
classify the relation (equivalent, complement, one implies the other, overlapping, disjoint,
unrelated) with structured JSON output, then scores it:

- **Candidates:** each Kalshi market's 10 most similar Polymarket questions closing within a
  week (on the sample: 720 pairs, containing 10 of the 11 exactly tradable pairs).
- **Labels:** the contract-terms parser labels every pair where both sides parse; you can add
  hand labels for anything else with `pmarb label`. Every label is checked against how both
  markets actually settled (10 of 10 agree on the sample).
- **Metrics:** precision and recall for "tradable" (same or opposite, direction must be right)
  vs the text matcher. On any-topic markets (elections, sports) with no parser, it reports how
  often an LLM "same bet" call is contradicted by the two settlements, a lower bound on errors.

Baseline on the sample's 396 labelled candidates: the text matcher's tradable precision is
**8%** (recall 20%). The LLM numbers appear once `llm-judge` has been run; responses are cached
in `llm_cache.jsonl`, so a run is paid for once and the evaluation is reproducible.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

make test             # 57 tests, offline
make sample           # Part 0 on the bundled real data -> reports/live/
make research-sample  # Studies 1-4 on the bundled sample -> reports/research_sample/

make fetch-research   # wider pull (internet, no keys): 2025-2026 markets from Kalshi's live
                      # and historical endpoints, hourly prices, minute prices around every
                      # CPI/FOMC release, fed funds futures (Yahoo) and EFFR (FRED), plus an
                      # any-topic universe for Study 4 -> data/research/
make research         # Studies 1-4 on that -> reports/research/
```

On Windows without `make`, set `$env:PYTHONPATH="src"` and run
`python -m pmarb.cli fetch-research --start 2025-01-01 --wide`, then
`python -m pmarb.cli research`. Requests are cached under `data/raw/`, so an interrupted pull
resumes.

**Study 4 with your own key.** `pip install anthropic`, set `ANTHROPIC_API_KEY`, then:

```bash
python -m pmarb.cli llm-judge --data data/research --dry-run            # size and token estimate
python -m pmarb.cli llm-judge --data data/research --labelled-only      # cheapest useful run
python -m pmarb.cli llm-judge --data data/research --wide --limit 500   # any-topic pairs
python -m pmarb.cli research                                            # scores them
```

`--model` picks the model (default in `llm_match.py`, or `PMARB_LLM_MODEL`); judgments from
several models are scored side by side.

**FedWatch history by hand.** If Yahoo has no data for expired futures, put a CSV at
`data/research/fedwatch_manual.csv` with columns `date, meeting, step, prob` (`step` in 25bp
moves: −1 = cut 25, 0 = hold) and Study 3 uses it as the benchmark.

## Part 0 method: from questions to locked-in trades

### Data (no API keys, no paid data)

| Venue | Endpoint | What it gives |
|---|---|---|
| Kalshi | `GET /trade-api/v2/markets?series_ticker=…&status=settled` | market metadata, rules, result |
| Kalshi | `GET /series/{s}/markets/{t}/candlesticks` (falls back to `/historical/markets/{t}/candlesticks`) | hourly **bid, ask** and last price |
| Polymarket | Gamma `GET /tags`, `GET /markets?closed=true&tag_id=…&end_date_min=…` | question, rules, YES/NO token ids, result |
| Polymarket | CLOB `GET /prices-history?market={token}&fidelity=60` | hourly price (**no bid/ask**) |

Every response is cached as JSON under `data/raw/`. Gamma stops paging after an offset of
about 2,000, so the fetcher pulls by topic tag and splits date windows until each fits.
Both venues are normalised into one `markets` table and one `quotes` table (`schema.py`).

### Contract terms, not wording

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

### Costs that count

`net edge = payout − ask price of every leg − fees`, per bar.

- **Kalshi**: YES at the hourly ask, NO at 1 − bid; an empty side of the book is not
  tradable. Taker fee `ceil_to_cent(0.07 × contracts × P × (1 − P))` per order.
- **Polymarket**: the public history has one price, so buying either side costs that price
  plus a 1¢ half-spread. A 3-hour trailing median removes single-hour spikes (0.03 → 0.31 →
  0.03) using past data only. Fee 0 by default, configurable.
- Timestamps are rounded to the minute before hourly bars are built, because Polymarket
  samples arrive seconds after the hour; without that they land an hour late and create fake
  gaps around data releases.

### Backtest

`backtest.py` turns hourly net edges into **episodes** (consecutive profitable hours) and for
each records length, peak edge, the edge you get trading **one bar after** the signal, 100
contracts, days until resolution, and **realized P&L from what each leg actually paid**.

## Limitations

- **Sample size.** The bundled data has one CPI release and one Fed meeting with prices on
  both venues. Study 1's bootstrap resamples pairs that share a release, so its intervals are
  too narrow; Studies 1 and 3 need the wider pull before they say anything.
- **No Polymarket order book.** Its public history is one price, so its spread is assumed
  (1¢), which matters for the cost band and the backtest; Kalshi bid/ask are bar closes.
- **Hourly bars for news.** Releases are absorbed in seconds to minutes; minute data narrows
  this, tick data would be better.
- **Study 4 labels.** Parser labels cover only CPI, GDP and Fed contracts; elsewhere the check
  is hand labels plus settlement agreement, which catches some errors but not all.
- **FedWatch method.** The benchmark uses CME's published single-meeting method; meetings
  close together and a missing previous-month contract fall back to the EFFR.
- **Size, execution, access.** Depth is not public (100 contracts assumed), legs on two venues
  don't fill atomically, eligibility depends on where you live, and moving money between the
  venues has costs not modelled. Fee schedules change; check both venues' pages.
- **Parsing is rule-based.** New wording needs a new rule; unreadable markets are skipped,
  never guessed. A human should read both rule sets before trading.

## Repository layout

```
src/pmarb/
  config.py         every assumption in one place
  http.py           cached, rate-limited HTTP client
  kalshi.py         Kalshi markets (live + historical) and candlesticks
  polymarket.py     Gamma markets (tags, window splitting) + CLOB price history
  schema.py         common markets/quotes tables
  contracts.py      question -> (family, outcome interval)
  structures.py     direct / complement / ladder trades, payout checks, per-bar costs
  matching.py       text matcher + resolution-risk flags (baseline)
  fees.py           venue fee models
  backtest.py       Part 0: episodes, execution lag, realized P&L
  pairs.py          the same event priced on both venues, bar by bar
  events.py         CPI and FOMC release calendar
  discovery.py      Study 1: VECM, information shares, Granger, event study
  limits.py         Study 2: cost band, threshold AR, regression, out-of-sample logit
  calibration.py    Study 3: Brier, log loss, calibration, head to head
  fedwatch.py       Study 3: fed-funds-futures-implied FOMC probabilities
  llm_match.py      Study 4: candidates, labels, LLM judge, evaluation
  research_fetch.py wider data pull for the studies
  research.py       runs Studies 1-4 and writes RESULTS.md
  plots.py          charts
  synthetic.py      generated demo data (clearly labelled)
  cli.py            fetch | report | demo | fetch-research | research | llm-judge | label
tests/              unit tests (simulations with known answers for the estimators)
data/sample/live/   real data fetched Nov 2026
reports/live/       Part 0 results
reports/research_sample/  Studies 1-4 on the sample (preliminary)
```
