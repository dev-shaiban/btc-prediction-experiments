# Can AI predict Bitcoin? Three experiments, three times no

I tried three ways of using an AI model to trade Bitcoin, and backtested each one on real
market data with fees, slippage and funding included. **None of them found an edge.** This
repository has the code, the results and the mistakes.

> Research code, not financial advice, and not a strategy to trade. Nothing here holds a
> wallet or exchange key, or places an order.

| | [poly](poly) | [poly-trend](poly-trend) | [kronos-trend](kronos-trend) |
| --- | --- | --- | --- |
| Question | Can a judgement model beat Polymarket's 5-minute markets? | Does the same model help an hourly trend rule? | Can a model built to forecast candles do better? |
| Model | [Jev](https://console.typesafe.ai) (TypeSafe) | Jev | [Kronos-base](https://github.com/shiyu-coder/Kronos), run locally |
| Sample | 840 windows, 3 days | 17,520 hours, 2 years | 2,599 days and 17,520 hours |
| Direction right | 53% | not measured directly | 45.5% daily, 51.2% hourly |
| Result | -0.8 and -0.5 points against break-even on held-out data | -10.8% trading alone; as a filter it rejected every trade | -23.3% daily, -92.4% hourly |
| Same period, buy and hold | does not apply | +27.5% | +636.7% daily, +8.6% hourly |

## What I took away

- **Being right half the time is not enough, because every trade costs money.** On hourly
  bars, fees took about 9% of the amount risked on each trade. The trend rule earned about
  0.5% before fees. That gap is the whole loss.
- **The models' confidence meant little.** Jev claimed about 80% on 5-minute markets and was
  right 53% of the time. On hourly bars, its more confident calls did not win more often.
- **A bigger, specialised model did not help.** Kronos had a larger error than simply assuming
  the price would not move, on both timeframes.
- **Most of the work is not fooling yourself.** Every project had bugs or wrong claims that
  I only found when cleaning it up. Each README lists them, with what they changed.

## Update, January 2027: newer models did not change the answer

I ran the hourly experiment again with its prompt errors fixed, a newer Jev, and Google's
Gemini Decision 2. Over the same 22 months **Gemini lost 26.9% and Jev lost 29.6%**, while
buying and holding made 4.0%. On three new months Gemini made 4.0% and Jev lost 0.6%, but
always betting on a fall, with no AI, made 25.0%. The
[full results](poly-trend/README.md#follow-up-a-fixed-prompt-a-newer-jev-and-gemini) include
the caveats.

## How the experiments connect

1. **poly** asked about the next five minutes. The price of the bet already contained what
   the model knew.
2. **poly-trend** moved to trades lasting hours or days, where a win pays twice what a loss
   costs, so being right 37% of the time would be enough. Neither the rule nor the model
   managed it, and two newer models later failed too.
3. **kronos-trend** kept that trading engine and replaced the judgement model with one trained
   on candlestick data.

## Layout

```
poly/            experiment 1, self-contained
poly-trend/      experiment 2
kronos-trend/    experiment 3
backtest-core/   the backtest engine experiments 2 and 3 share
```

Each folder is its own Python project, managed with [uv](https://docs.astral.sh/uv/), and its
README explains how to run it. To run a project's tests:

```bash
cd poly-trend
uv run pytest
```

The tests need no API key, GPU or network. For the backtests, market data comes from free
public endpoints and is downloaded on first use. Only the Jev experiments need an API key.

### The backtest engine

`backtest-core` is meant to be strict about the ways a backtest invents profit:

- A signal is filled at the **next** bar's open, never at the price that produced it.
- When a bar touches both the stop and the target, the smaller bars inside it decide which
  came first. If they cannot, it counts as a loss.
- A price gap through a stop fills at the worse price.
- Fees, slippage and funding are charged on every trade.
- Tests change future prices and check that past signals and trades stay the same.

## License

[MIT](LICENSE). Kronos is a separate MIT-licensed project and is not included here.
