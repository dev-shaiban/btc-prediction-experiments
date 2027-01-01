# poly-trend: does an AI model improve an hourly Bitcoin trend rule?

*Experiment 2 of 3. [Overview](../README.md) · [previous: 5-minute markets](../poly/README.md)
· [next: a forecasting model](../kronos-trend/README.md)*

**No.** Over two years the rule lost 35.7%, the model trading on its own lost 10.8%, and the
model used as a filter rejected every trade. Buying and holding made 27.5%. A
[later run](#follow-up-a-fixed-prompt-a-newer-jev-and-gemini) with a fixed prompt and two newer
models lost as well.

> Research code, not financial advice. It prints setups; it holds no exchange key and never
> places an order.

## The idea

My [first experiment](../poly/README.md) needed the model to be right more often than the
market's own price, every five minutes. Here I wanted easier arithmetic: hold trades for hours
or days, and aim to win twice what you risk. Such a strategy breaks even when it is right only
one time in three, plus costs.

I compared three strategies on the same trading engine:

- **A: rule only.** Buy when the price breaks above its 20-hour high and the 4-hour trend is
  up. The mirror image for selling.
- **B: rule + model filter.** For every setup the rule finds, ask Jev whether the breakout
  looks real. The model can only say no.
- **C: model decides.** Ask Jev for LONG, SHORT or NEUTRAL every hour, and trade the calls it
  is at least 55% confident in.

The rules and thresholds were fixed before the first backtest.

## Results

BTCUSDT perpetual futures, 17,520 hourly bars, 6 October 2024 to 6 October 2026.

| | A: rule | B: filter | C: model | buy and hold |
| --- | --- | --- | --- | --- |
| trades | 462 | 0 | 138 | 1 |
| win rate | 34.2% | | 35.5% | |
| win rate needed to break even | 37.1% | | 38.0% | |
| average result per trade | -0.086R | | -0.073R | |
| 95% interval | -0.22 to +0.04 | | -0.30 to +0.16 | |
| **net result** | **-35.7%** | **0%** | **-10.8%** | **+27.5%** |
| largest drop | 44.3% | | 25.3% | 55.8% |

*R is the amount risked on a trade, 1% of the account. -0.086R means losing 8.6% of that
amount on an average trade.*

**Before costs, both strategies earned almost nothing.** Costs decided the result:

| average per trade | A: rule | C: model |
| --- | --- | --- |
| before fees and funding | +0.005R | +0.017R |
| fees | -0.089R | -0.081R |
| funding | -0.003R | -0.009R |

Price moving at random between a stop at -1R and a target at +2R reaches the target one time
in three. Both strategies won 34% to 36% of the time, which is about what no skill looks like.
C lost less mainly because it traded less.

Both intervals include zero, so this does not prove the strategies lose money before luck. It
does show no sign of an edge.

### The model as a filter (B)

- It named a trending regime for 97% of setups, almost always matching the rule's direction.
- Asked whether the evidence supports the breakout, it answered between 0.24 and 0.44, never
  reaching my 0.50 threshold. So it rejected all 823 setups.
- On average that was accurate: it said 33.3%, and 33.2% of the setups won. But it could not
  tell good setups from bad ones. The fifth it liked least won 34.8%, the fifth it liked most
  35.2%.
- A threshold of 0.40 would have shown a small profit, on 32 trades. I did not use it,
  because picking a threshold after seeing the results is how you fool yourself.

### The model's own calls (C)

It said NEUTRAL 62% of the time. I scored all 6,467 directional calls that could be traded,
not just the confident ones:

| confidence | calls | average stated | actually won |
| --- | --- | --- | --- |
| below 0.50 | 5,470 | 42% | 35% |
| 0.50 to 0.55 | 705 | 52% | 32% |
| 0.55 to 0.60 | 263 | 57% | 35% |
| above 0.60 | 29 | 61% | 45% |

It was overconfident, and up to 0.60 more confidence did not mean more wins. Always answering
"35%" would have been a better forecast (Brier score 0.227 against 0.238). Calls in
neighbouring hours overlap, so there is less independent evidence here than the counts suggest.

### Other checks

- **Other stop and target sizes** (`--grid`): 13 of 16 combinations lost money. The best
  made +0.061R per trade.
- **By half-year:** -17.9%, -21.9%, +1.7%, -1.5%.
- **Funding:** the 50 trades opened while funding was negative averaged +0.315R. I noticed
  this afterwards, and five trades in the first half-year drive much of it, so it is an idea to
  test on new data, not a finding.
- **Open interest** could not be tested. Binance keeps only about a month of it.

## Follow-up: a fixed prompt, a newer Jev, and Gemini

*Run from 31 December 2026 to 1 January 2027.* Three months later I asked whether the flaws
below, or the model itself, were the reason for the loss. I fixed the two labelling errors,
removed the dates, and asked one question, LONG, SHORT or NEUTRAL, to two newer models: Jev
1.16 and Google's Gemini Decision 2. Every LONG or SHORT answer was a trade signal. Stops,
targets, costs and the one-trade-at-a-time rule stayed the same.

I set two conditions for success before seeing any result: a positive average per trade, and
more confident calls earning more. **Neither model met them.**

**The two-year sample**, 18 October 2024 to 30 August 2026 (16,328 hours):

| | trades | win rate / needed | average per trade | 95% interval | net result |
| --- | --- | --- | --- | --- | --- |
| Gemini Decision 2 | 688 | 36.3% / 37.6% | -0.036R | -0.14 to +0.07 | **-26.9%** |
| Jev 1.16 | 774 | 36.4% / 37.7% | -0.036R | -0.13 to +0.07 | **-29.6%** |
| rule only | 436 | 34.4% / 37.3% | -0.085R | -0.22 to +0.05 | -33.6% |
| always LONG | 1,422 | 34.5% / 38.5% | -0.117R | -0.19 to -0.05 | -83.6% |
| always SHORT | 1,381 | 33.3% / 37.4% | -0.118R | -0.19 to -0.04 | -82.9% |
| buy and hold | 1 | | | | **+4.0%** |

**New data**, 6 October to 30 December 2026 (2,040 hours), when Bitcoin fell 43%:

| | trades | win rate / needed | average per trade | 95% interval | net result |
| --- | --- | --- | --- | --- | --- |
| Gemini Decision 2 | 99 | 38.4% / 36.7% | +0.050R | -0.23 to +0.34 | **+4.0%** |
| Jev 1.16 | 118 | 36.4% / 36.3% | +0.005R | -0.25 to +0.27 | **-0.6%** |
| rule only | 60 | 36.7% / 37.5% | -0.025R | -0.37 to +0.33 | -2.1% |
| always LONG | 190 | 26.8% / 38.2% | -0.324R | -0.50 to -0.14 | -47.0% |
| always SHORT | 189 | 42.3% / 37.9% | +0.128R | -0.08 to +0.34 | **+25.0%** |
| buy and hold | 1 | | | | -44.4% |

- **The newer model was not better.** On the two-year sample both models averaged -0.036R, and
  they gave the same answer in 89% of hours.
- **Gemini's small gain on the new data is not evidence of skill.** Its interval includes zero.
  Of its 517 directional calls, 471 were SHORT in a falling market, and always going SHORT
  made far more.
- **Confidence still did not pick winners.** On the two-year sample, Gemini's most confident
  fifth of calls lost 0.065R on average and Jev's lost 0.120R. On the new data, Gemini's least
  confident fifth did best.
- **Costs still decided it.** On the two-year sample both models made about +0.05R per trade
  before fees and paid 0.085R in fees.
- **Limit orders lost less, but still lost.** With an order at the signal price, cancelled
  after an hour, the two-year results were -15.0% for Gemini and -17.0% for Jev. On the new
  data they were +3.9% and +2.0%.

What to keep in mind:

- **I stopped Gemini at 95%**, before scoring any of its two-year answers, so its last five
  weeks are missing. The first table uses the same hours for every row. On the whole sample,
  to 6 October, Jev lost 33.6%.
- **Gemini may remember this period.** I found no training cutoff for it, and the real prices
  could give the dates away. That makes a profit hard to trust, but it lost anyway.
- Jev's prompt and version changed together, so I cannot say what each did. The original
  prompt, traded the same way on the whole sample, lost 45.3%.
- The new data is three months and about 100 trades per model: too few to rank them.
- Gemini ran on its free tier. Jev used 38.4 million tokens, about $1.61 by my estimate.
- Everything is in [`followup.py`](followup.py), including the rules I fixed beforehand. The
  published answers reproduce both tables without an API key.

## What I got wrong

I found these while preparing the code for release. The results above are regenerated with the
fixes, using the model answers I had already paid for.

| problem | effect |
| --- | --- |
| The confidence table claimed to cover every call, but covered only the 138 that were traded. | It hid 98% of the calls. The conclusion held. |
| 231 traded hours had no minute-by-minute prices, because failed downloads had been cached as if complete. The README said 3 hours. | None in the end: with the full data, every trade came out the same. |
| The last bar was saved before it had closed. | Buy and hold changed from +28.0% to +27.5%. |
| I wrote that fees cost 0.063R per trade. | They cost 0.089R. |
| Half-year returns were measured against the starting balance instead of the balance at the time. | The table was wrong for every period after the first. |

**Three flaws are still in the original results**, because fixing them means buying 18,000 new
answers. The follow-up above fixes the first two and removes the dates:

- Two numbers shown to the model were fractions labelled as percentages. A 1.2% trend gap was
  shown as `0.012` under a name ending in `_pct`.
- The model was told each bar's opening time as the decision time, one hour early.
- The model was shown dates. If its training data covers this period, it may have known what
  happened. That could only have helped it.

## Limits

- One asset, about two years and three months, two model families.
- Orders always fill completely, and large orders do not move the price.
- Funding is charged up to the end of the bar in which a trade closes.

## Run it

```bash
uv sync
uv run trend backtest --end 2026-10-06T08:00          # strategy A, on the sample above
uv run trend backtest --end 2026-10-06T08:00 --grid   # plus other stop and target sizes
```

The first run downloads about 17 MB from Binance. Leave out `--end` for the latest two years.

Strategies B and C need a [TypeSafe](https://console.typesafe.ai) key and **cost money**:

```bash
cp .env.example .env                                  # then add your TYPESAFE_API_KEY
uv run trend backtest --strategy c --max-bars 50      # a cheap test
uv run trend backtest --strategy all                  # everything
```

I paid $1.62 for C (38.6 million input tokens) and about $0.08 for B. Answers are cached, so
you pay for each only once.

```bash
uv run trend positioning   # the last month of trades, split by open interest
uv run trend run           # watch live, print setups each hour (strategy A)
```

To score the follow-up from its published answers, free and without a key:

```bash
uv run python followup.py analyse    # a few minutes the first time, for the market data
```

To ask the models yourself, see the top of [`followup.py`](followup.py). Gemini needs a
`GEMINI_API_KEY` and its free tier allows 10,000 questions a day. When that runs out, the script
waits for the reset, often without printing anything.

## Data

- [`results/filter_answers.csv`](results/filter_answers.csv): the model's answer on all 823 setups
- [`results/decisions.csv`](results/decisions.csv): its call and confidence for every hour
- [`results/trades_rule.csv`](results/trades_rule.csv) and
  [`results/trades_model.csv`](results/trades_model.csv): every trade of A and C
- [`results/followup_gemini.csv`](results/followup_gemini.csv) and
  [`results/followup_jev.csv`](results/followup_jev.csv): every follow-up answer, with its
  probabilities

## The rule in full

| part | value |
| --- | --- |
| trend filter | 4-hour EMA21 above EMA55, and price above EMA55 (mirrored for shorts) |
| entry | hourly close beyond the previous 20 hours' high or low, filled at the next open |
| skip if | ATR(14) is below 0.15% of price |
| stop and target | 1.5 and 3 times ATR(14) |
| time limit | 48 hours |
| size | risk 1% of the account, at most 3x leverage |
| costs | 0.04% taker, 0.02% maker for targets, 0.02% slippage, actual funding |

Settings are in `.env.example`. The backtest prints a fingerprint of the rule
(`a65a01157daa`), so a changed rule is visible.

## License

[MIT](../LICENSE)
