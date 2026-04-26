# Project 6 — Technical Indicators & Theoretically Optimal Strategy

This project does two things:

1. Implements a **suite of technical indicators** that the later learning-based strategies will consume as features.
2. Builds a **Theoretically Optimal Strategy (TOS)** — the best possible long/short performance you could achieve if you had perfect foresight one day ahead — to use as a ceiling reference.

## Indicators (`indicators.py`)

All five indicators are implemented in NumPy/Pandas with no TA-Lib dependency. Each function accepts a price `DataFrame` and a window length and returns a same-shape `DataFrame` of indicator values.

| Indicator | What it captures |
|---|---|
| **Bollinger %B** | Position of price within a (mean ± k·σ) channel — mean-reversion / volatility-breakout signal. |
| **Momentum** | Lagged percent change — directional persistence. |
| **EMA-ratio** | Price ÷ N-period EMA — trend strength normalized to the price level. |
| **PPO** | Percentage Price Oscillator (MACD scaled by the slow EMA) — trend acceleration. |
| **CCI** | Commodity Channel Index — z-score of typical price about its rolling mean. |

`testproject.py` plots each indicator alongside the underlying price into `images/` for visual inspection.

## Theoretically Optimal Strategy (`TheoreticallyOptimalStrategy.py`)

The "cheat" reference. Each day, look one day ahead:

- next-day return positive → go **long 1,000 shares**
- next-day return negative → go **short 1,000 shares**

Constraint: net position must always be one of `{-1000, 0, +1000}`. A single trade therefore moves 1,000 or 2,000 shares to flip sides.

Run with:

```bash
python testproject.py
```

`marketsimcode.py` is a slimmed-down market simulator (the same one as Project 3) configured to accept an in-memory orders DataFrame; `testproject.py` uses it to compare TOS against a buy-and-hold benchmark.

## Result figures

| Bollinger bands | Bollinger %B | Momentum |
|---|---|---|
| ![](./images/bollinger.png) | ![](./images/b_percent.png) | ![](./images/momentum.png) |

| EMA ratio | PPO | CCI |
|---|---|---|
| ![](./images/ema.png) | ![](./images/ppo.png) | ![](./images/cci.png) |

| Theoretically Optimal Strategy vs. Benchmark |
|---|
| ![](./images/TOSvBenchmark.png) |

## Why this scaffolding matters

The TOS performance is the **upper bound** any strategy in Projects 8 should approach. The indicator library is the **feature store** Projects 8 will use. Any improvement in either component pays compounding dividends downstream.
