# poly: can an AI model beat Polymarket's 5-minute BTC markets?

*Experiment 1 of 3. [Overview](../README.md) · [next: an hourly trend rule](../poly-trend/README.md)*

**An experiment, with a negative result.** I wanted to know whether an AI judgement model
could look at live Bitcoin data every five minutes, say "UP 70%", and be right often enough
to make money buying that side on Polymarket.

It could not. Over 840 real windows the model called the direction right about 53% of the
time while claiming about 80% confidence. On the most recent 20% of windows it did not beat
the price of the contract.

The code is here so you can check it, rerun it, or reuse the harness. It never touches a
wallet, holds a private key or places an order: it only reads public data and prints.

> Research code, not financial advice, and not a strategy to trade.

## The idea

Polymarket lists a market for every 5-minute window: will BTC finish at or above where it
started? A share costs roughly its implied probability and pays $1 if it wins.

1. Every five minutes, collect public data: Binance spot candles, perp funding and open
   interest, Coinbase and Kraken prices, and the live Polymarket order book.
2. Compute every number in code and send the result to
   [Jev](https://console.typesafe.ai), TypeSafe's judgement model, which returns a
   probability for UP or DOWN.
3. Print a signal **only** if that probability beats the price you would pay.
4. A person decides whether to buy.

The hurdle is the price, not 50%. A share bought at 0.51 has to win 51% of the time to
break even; one bought at 0.78 has to win 78%.

## What I did

I replayed 840 consecutive windows (2 to 5 October 2026), once at the window open (+2s) and
once mid-window (+150s), and asked the model about each. The 0.65 probability threshold was
fixed in advance, and the last 20% of windows were held out in time order.

## Results

| | open (+2s) | recheck (+150s) |
| --- | --- | --- |
| direction hit rate | 52.6% | 53.7% |
| average probability claimed | 82.4% | 78.4% |
| Brier score, model (lower is better) | 0.337 | 0.298 |
| Brier score, Polymarket's own price | 0.249 | 0.155 |
| margin over break-even at `p >= 0.65`, all windows | +2.9pp (n=794) | +0.4pp (n=748) |
| **same, held-out windows** | **-0.8pp (n=157)** | **-0.5pp (n=144)** |
| baseline: always buy the favourite, per $100 | -$0.97 | -$1.24 |

A Brier score of 0.25 is what you get by always answering 50%.

- **The model was worse than a coin flip as a forecaster**, because it was so overconfident.
  Polymarket's own price was better at both points, and far better mid-window.
- **The apparent profit did not survive the split.** Across all windows the open run looks
  like +$5.69 per $100. On held-out windows it is -$1.76.
- **Hit rate alone is misleading.** Mid-window the favourite wins 77% of the time, and
  buying it still loses money, because it costs 0.78.
- **The "is there a real directional push?" question was useless as a filter.** Its median
  answer was 0.12 and its maximum 0.34, so my original threshold of 0.55 could never pass.

The held-out margins have a standard error of about 4 percentage points. This shows no
evidence of an edge; it does not prove that a small one is impossible. The +150s run also
shows a positive held-out return per $100 (+$4.37) despite its negative margin, because a
few cheap long-shot wins dominate an average that small.

### Bugs I found afterwards

While preparing this repository for release, the replay turned out to have bugs. They are
fixed and covered by tests, but **the numbers above come from the original runs and have not
been regenerated.**

| bug | effect on the results above |
| --- | --- |
| **Lookahead in the Coinbase and Kraken prices.** The replay used the candle that *opens* with the window, whose close is the price at the window's *end*. | The model was shown part of the answer, and still had no edge. Its accuracy above may be flattered. |
| **The +150s run was blind to the window.** Price movement inside the window was filtered out. | The model saw it only through the Polymarket price. That run does not fairly test a mid-window evaluation. |
| **Replayed order books were aged against today's clock.** | Every window was refused as stale, so the complete signal rule was never tested. The table does not depend on it: it is computed from the raw probabilities and prices. |
| **Funding percentile used future funding rates.** | Small. |
| **The regime multiplier was applied twice** under `soft_raise`, and once when the policy was `none`. | None on the table; live signals would have been too strict. |

I also measured what each data block contributed by removing it on 105 held-out windows.
Removing derivatives data made the Brier score 0.025 worse; removing the venue prices or the
regime label changed it by less than 0.002. That is one small run made before the fixes, so
treat it as a hint. The venue figure in particular is affected by the lookahead bug.

### Other limits

- Three days, one asset, one model.
- Polymarket does not archive order books, so the price paid is the historical mid plus an
  assumed half-spread of 0.005.
- The original runs used 1-minute price bars from a Polymarket endpoint that has since been
  retired. The replay now asks for the price at the exact evaluation second instead.
- Outcomes use a Binance proxy for the Chainlink feed that settles the market.
- Binance returns at most 500 open-interest points per request, so the earliest windows in a
  3-day replay have no open-interest data.

Per-window data is in [`results/`](results): [`open_2s.csv`](results/open_2s.csv) and
[`recheck_150s.csv`](results/recheck_150s.csv). Their `decision` and `reason` columns show
the stale-book bug.

## How the market settles, and why it matters

These markets resolve on **Chainlink's BTC/USD 60-second TWAP**, comparing the TWAP at
the end of the named window against the price at the beginning:

> resolves Up if the TWAP of the time range in the title is greater than or equal to the
> price at the beginning of that range

That is not a Binance candle close. Binance is a major constituent of the aggregated
Chainlink price, so the two agree almost always, but a window that closes within a few
dollars of its strike can resolve the other way. This is why:

- The strike proxy is a **TWAP60 built from Binance 1-second candles**, using the same
  60-second construction, rather than a single candle close.
- Near-strike windows are **refused** rather than traded (the dead-zone guard). A
  window sitting on its strike is decided by smoothing noise, not by forecastable
  pressure.
- Residual mismatch remains **unmodelled label noise** in every number the backtest
  reports.

## Setup

```bash
uv sync
cp .env.example .env      # then put your TYPESAFE_API_KEY in it
```

Get a key at https://console.typesafe.ai/keys. Only the model calls need it; `poly
state` runs without one.

## Commands

```bash
poly state          # assemble and print the current window's state (no model call)
poly once           # one full evaluation right now (calls Jev, does not journal)
poly run            # watch every window and print signals as they appear
poly run --recheck  # also evaluate each window at +150s
poly report         # score the live journal: hit rate, calibration, PnL
poly backtest       # replay history with no lookahead and report whether it works
```

`poly once` deliberately does not write to the journal: ad-hoc runs should not
contaminate the record the report and the calibration analysis are built from. Only
`poly run` journals.

### `poly backtest`

```bash
poly backtest --days 3                  # ~800 windows
poly backtest --days 1 --limit 40       # a quick look
poly backtest --eval-offset 150         # score the +150s recheck point instead
poly backtest --csv my_run.csv          # per-window rows for your own analysis
```

It reports hit rate, Brier score, calibration, a threshold sweep, a per-regime breakdown,
block ablations, and returns against always buying the favourite. It always replays the most
recent days, so it will not reproduce the October sample exactly.

**Cost.** Each 840-window run used about 3.9M input tokens, about $0.16 at the $0.042 per
million I paid, plus a few cents for ablations. All other data comes from free public
endpoints. Replays and labels are cached in `backtest_cache/`; model answers are not, so
every run pays for them again.

## How a signal is produced

**State** (all computed in code; the model never does arithmetic) covers:

| Block | Contents |
| --- | --- |
| `price` | last trade, TWAP60 at window open and now, the in-progress candle |
| `recent_5m_candles` | 12 closed candles with volume, taker-buy ratio and trade count |
| `recent_1m_candles` | 30 closed candles |
| `derived` | returns over 1/5/15/60m, ATR14, realised vol, taker-buy ratio, run length, range position |
| `derivatives` | funding rate and its 30-day percentile, mark-index basis, open interest and its 5m change and z-score |
| `venues` | Binance, Coinbase and Kraken quotes with dispersion and read skew |
| `regime` | NORMAL / SESSION_BOUNDARY / EVENT / VOL_SPIKE with the shock latch state |
| `calendar` | session and funding clocks, scheduled macro events |
| `data_gaps` | what is missing from the picture, so the model knows what it is not seeing |

Why derivatives are in there: open interest for BTCUSDT runs around $8B while a single
5-minute spot bar is roughly $2M. Positioning dwarfs spot flow at this horizon, and
liquidation cascades are the main mechanism by which a 5-minute move becomes directional
rather than choppy.

**Questions** (one request, evaluated in parallel over the same state):

1. `direction` — a Choice between UP and DOWN, worded to mirror the market's own
   resolution rule exactly.
2. `directional_push` — a Noul: is there a clear, persistent directional push, or is
   the picture choppy and contradictory? Read as "probability that a push exists", so a
   confident *no* is a low value.

**Decision rule** (all thresholds in `.env`; `multiplier` is 1 unless the regime's policy is `soft_raise`):

```
P_MIN 0.65   QUALITY_MIN 0.30   EDGE_MIN 0.04   SPREAD_MAX 0.03   DEADZONE 1.0 bps

hard floors, always:  spread <= 0.05, depth >= $200, book age <= 60s
signal iff  p_dir >= P_MIN
       and  push >= QUALITY_MIN
       and  p_dir - ask_dir >= EDGE_MIN * multiplier
       and  spread <= SPREAD_MAX / multiplier
       and  |TWAP distance from open| >= DEADZONE * multiplier   (mid-window only)
       and  no data gap touching price or market
```

Two details that are easy to get wrong and are pinned by tests:

- **Edge is measured against the ask, not the mid.** The mid is a number you cannot
  trade.
- **The dead zone only applies once the window has started moving.** At the open the
  distance from the strike is zero for everyone, so applying it there would refuse every
  window and the tool would look like "no edge" for a purely mechanical reason.

Sizing is printed per $100 staked (`100 / ask` shares) plus the bankroll-free Kelly
fraction `(p - ask) / (1 - ask)`, capped at 0.25. No account size is needed or stored.

## Regimes and the volatility latch

Clocks (US equity open and close, the perp funding times, and a hand-seeded macro event
file) say *when* risk widens, never which way price goes, so they feed the guard side of
the decision.

A volatility shock latches `VOL_SPIKE` for `REGIME_COOLDOWN_WINDOWS` windows **after**
the spike window (three affected windows in total by default). Clearing the moment the
z-score normalises would hand the model an "everything is normal" state one candle after
a cascade, which is exactly the wrong moment to re-enable trading. A violent *reversal*
is itself a footprint, so a spike-and-revert chains the latch and extends it.

Scheduled macro events come from `events.yaml`, which is seeded by hand on purpose: no
reliable free automated calendar exists. Until you add dates the `EVENT` regime is inert,
and the state reports that as a data gap so an inert guard is visible rather than
mistaken for "no events happened".

Policies are `none`, `soft_raise` (multiply `EDGE_MIN` and the dead zone by `REGIME_MULT_*`,
divide `SPREAD_MAX` by it) or `hard_skip`. Only `SESSION_BOUNDARY` ships with a non-default
policy (`soft_raise`, 1.5x): its calls were right 45.5% of the time against about 54% for
normal windows. With 55 windows that is weak evidence, so it raises the bar rather than
skipping them.

## Tests

```bash
uv run pytest
```

The tests run offline. They cover the no-lookahead boundaries, the decision rule, the regime
latch, the session clocks, market slugs, and one-record-per-window journaling.

## Layout

```
src/poly/
  parsing.py      lenient parsing of third-party JSON
  config.py       every tunable, from .env
  clock.py        cached exchange clock offset
  feeds_spot.py   Binance spot klines (5m/1m/1s)
  feeds_deriv.py  funding, mark-index basis, open interest
  feeds_venue.py  Coinbase and Kraken quotes, timestamp-aligned
  calendar.py     session, funding and event clocks
  regime.py       pure regime classification with the shock latch
  features.py     deterministic features
  polymarket.py   slug resolution and live book
  state.py        assembles and validates the state sent to Jev
  jev.py          the two questions and typed answers
  decision.py     pure decision rule
  labels.py       realized outcome, computed the way the market settles
  journal.py      append-only record of every evaluation
  loop.py         candle-aligned runtime
  backtest.py     no-lookahead replay and metrics
  report.py       live forward record
  display.py      terminal rendering
```

## License

[MIT](../LICENSE)
