# kronos-trend: can a model built for candlesticks predict Bitcoin?

*Experiment 3 of 3. [Overview](../README.md) · [previous: an hourly trend rule](../poly-trend/README.md)*

**Not in this test.** [Kronos](https://github.com/shiyu-coder/Kronos) is an open model trained
to continue price charts. I asked it for a 24-bar forecast on every daily bar since October 2020 and
every hourly bar for two years. Its direction was no better than a coin flip, and its error
was larger than assuming the price would not move at all.

> Research code, not financial advice. It never places an order.

## The idea

The [previous experiment](../poly-trend/README.md) used a general judgement model. Kronos is
the opposite: a 102-million-parameter model that only knows candlesticks, free to run on my own
GPU. If any model could see something in a chart, it should be this one.

I asked two questions, in this order:

1. **Does the forecast know anything?** Compare its direction with what happened, with no
   trading involved.
2. **If so, does it make money?** Trade it with the engine from the previous experiment.

For each bar the model sees the last 400 bars and forecasts the next 24. If the average
forecast is more than half an ATR above the current price, go long. If it is that far below,
go short. This rule was fixed before the first forecast.

## Results: the forecast

| | daily | hourly |
| --- | --- | --- |
| forecasts scored | 2,176 | 17,097 |
| **direction right** | **45.5%** | **51.2%** |
| 95% interval | 40% to 53% | 49% to 53% |
| always answering "up" | 54.1% | 51.5% |
| average error | 26.3% | 1.8% |
| average error of "no change" | 6.9% | 1.0% |

- **Neither direction score can be told apart from a coin flip**, and always answering "up"
  did better on both.
- **The forecasts are far too large.** On daily bars the average predicted move was 5 ATRs. In
  2020 it predicted -40% on average over the next 24 days, while the price rose 19%.
- **It bets on reversals.** The more the price had risen, the more it predicted a fall
  (correlation -0.53 daily, -0.57 hourly). Bitcoin did not behave that way: the same
  correlation with what really happened was +0.14 daily and -0.05 hourly.

## Results: trading it

| daily, September 2019 to October 2026 | Kronos | trend rule | both agree | buy and hold |
| --- | --- | --- | --- | --- |
| trades | 225 | 65 | 2 | 1 |
| win rate | 35.1% | 47.7% | 0% | |
| average result per trade | -0.110R | +0.271R | -1.006R | |
| 95% interval | -0.27 to +0.06 | -0.07 to +0.62 | | |
| **net result** | **-23.3%** | **+18.4%** | **-2.0%** | **+636.7%** |
| largest drop | 25.9% | 5.0% | 2.0% | 83.5% |

| hourly, October 2024 to October 2026 | Kronos | trend rule | both agree | buy and hold |
| --- | --- | --- | --- | --- |
| trades | 1,649 | 478 | 15 | 1 |
| win rate | 35.1% | 37.0% | 53.3% | |
| average result per trade | -0.148R | -0.057R | +0.511R | |
| 95% interval | -0.21 to -0.08 | -0.18 to +0.07 | -0.26 to +1.28 | |
| **net result** | **-92.4%** | **-27.0%** | **+7.7%** | **+8.6%** |
| largest drop | 92.5% | 39.4% | 3.7% | 56.0% |

*R is the amount risked on a trade, 1% of the account. The trend rule is strategy A from the
previous experiment, but closing trades after 24 bars instead of 48.*

- **Daily, the direction was the problem.** Kronos lost 0.130R per trade before fees, which
  were only 0.013R.
- **Hourly, fees did most of the damage.** It was in a trade 96% of the time, paid 0.090R in
  fees each time, and lost another 0.060R before fees.
- **The profits in these tables are not evidence.** The daily trend rule's interval includes
  zero, and 15 hourly trades are far too few.
- **Closing trades sooner or later** (12 to 96 bars) lost money in every case. So did every
  quarter of both samples.

**On hourly bars, much of the signal is chance.** Kronos draws its forecasts at random, so I
repeated some with another random seed. On 200 hourly bars, 34% of the signals changed. On 150
daily bars, 1.3% did.

## What I got wrong

I found these while preparing the code for release. The results above are regenerated with the
fixes, from the saved forecasts.

| problem | effect |
| --- | --- |
| **I treated overlapping forecasts as independent.** Tomorrow's 24-day forecast covers almost the same days as today's. | My first write-up said the daily direction was *significantly worse* than chance (43.7% to 47.9%). With an honest interval, 40% to 53%, that claim is gone. |
| I scored the last 23 forecasts before their 24 bars had passed. | Small: 45.8% became 45.5%. |
| If the GPU ran out of memory, the retry used the same batch size, and would then have skipped bars. | None: it never happened in these runs. |
| The returns for each quarter were measured against the starting balance. | They made the later hourly losses look small. Each quarter lost 41% to 57%. |
| The `.env` file was documented but never read. | None on these results. |

## Limits

- One asset, one model size, one forecast length and one trading rule. This does not show that
  Kronos is useless elsewhere.
- I did not check whether its training data includes this period. If it does, that should have
  helped it.
- Every batch reuses the same random numbers, so the random part of the forecasts does not
  average out across batches.
- Flipping the daily signal looks tempting. I did not test it, because choosing a direction
  after seeing the answer proves nothing.

## Run it

You need the Kronos code, and a GPU for anything beyond a quick test.

```bash
git clone https://github.com/shiyu-coder/Kronos vendor/Kronos
git -C vendor/Kronos checkout 67b630e67f6a18c9e9be918d9b4337c960db1e9a
uv sync --extra model

uv run kronos-trend backtest --interval 1d --max-bars 50   # a quick test
```

The first run downloads the [model](https://huggingface.co/NeoQuasar/Kronos-base) (410 MB),
its [tokenizer](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) (16 MB) and the market
data. `uv run kronos-trend check` shows what is in place.

`uv sync --extra model` installs PyTorch 2.2.2 with GPU support, the version I used, which is a
large download (over 2 GB). Without a GPU, set `KRONOS_DEVICE=cpu` in `.env` for a slow test.

To repeat the results above:

```bash
uv run kronos-trend backtest --interval 1d --end 2026-10-20 --seed-audit-bars 150
uv run kronos-trend backtest --interval 1h --end 2026-10-20T10:00 --seed-audit-bars 200
```

On an RTX 3060 laptop GPU the daily run took about 18 minutes and the hourly run about 2.2
hours. Forecasts are saved as they are made, so an interrupted run continues and a repeat takes
seconds. Exact numbers can depend on the PyTorch version and GPU.

Two things to know if you use Kronos in your own backtest: the library does not switch the
model to evaluation mode, so dropout disturbs every forecast, and it has no seed option. This
code handles both.

## Data

- [`results/forecasts_1d.csv`](results/forecasts_1d.csv) and
  [`results/forecasts_1h.csv`](results/forecasts_1h.csv): predicted and actual average move for
  every bar
- [`results/trades_1d.csv`](results/trades_1d.csv) and
  [`results/trades_1h.csv`](results/trades_1h.csv): every Kronos trade

## License

[MIT](../LICENSE). Kronos is a separate MIT-licensed project and is not included here.
