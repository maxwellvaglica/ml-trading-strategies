# Project 8 — Manual vs. Learned Trading Strategies

The capstone. Pulls together every component built earlier — indicators, market simulator, supervised learners, Q-learning — and asks one question:

> Can a learned trading agent beat a hand-crafted rule-based agent on the same set of indicators, *after* realistic transaction costs?

## Strategies under test

### 1. Benchmark
Buy 1,000 shares on day 1, hold to the end of the period.

### 2. Manual Strategy (`ManualStrategy.py`)
Discretionary rules I hand-tuned using three indicators:

- **Bollinger %B** — mean-reversion at the bands.
- **Momentum** — directional confirmation.
- **CCI** — overbought/oversold confirmation.

The rule logic returns a target position `∈ {-1000, 0, +1000}` and the harness emits the orders required to reach it.

### 3. Strategy Learner (`StrategyLearner.py`)
A trainable agent built on top of a **bagged Random Tree classifier** (`BagLearner` over `RTLearner`). Pipeline:

1. Compute the same three indicators as the manual strategy → feature matrix `X`.
2. Generate target labels by looking `N` days ahead and discretizing future returns into `{LONG, FLAT, SHORT}` using a threshold tuned against the configured `impact`.
3. Train the bagged ensemble on `(X, y)` from the in-sample window.
4. At test time, predict a position label per day, debounce into orders, and feed those orders to the market simulator.

## Experiments

Both run with:

```bash
python testproject.py
```

### `experiment1.py` — Manual vs. Learned vs. Benchmark on JPM

In-sample (2008-01-01 → 2009-12-31) and out-of-sample (2010-01-01 → 2011-12-31) on JPM, starting cash $100k, $9.95 commission, 0.5% impact. Plots normalized portfolio value for all three strategies on both periods and reports cumulative return, mean / std of daily returns, and Sharpe ratio.

### `experiment2.py` — How sensitive is the learner to `impact`?

Sweeps `impact ∈ {0.000, 0.005, 0.010}` while holding everything else fixed. Two takeaways the figures make obvious:

- **Trade frequency falls as `impact` rises** — the learner endogenously becomes patient because frequent trades stop being worth it.
- **In-sample Sharpe falls almost linearly with `impact`** in this regime — the cost is tax on alpha, not just on returns.

## Result figures

### Experiment 1 — Manual vs. Learned vs. Benchmark on JPM

| In-sample | Out-of-sample |
|---|---|
| ![](./images/manual_vs_strategy_vs_benchmark_in_sample.png) | ![](./images/manual_vs_strategy_vs_benchmark_out_of_sample.png) |

### Manual Strategy detail (JPM)

| In-sample (2008–2009) | Out-of-sample (2010–2011) |
|---|---|
| ![](./images/JPM_manual_strategy_2008-01-01.png) | ![](./images/JPM_manual_strategy_2011-12-31.png) |

### Strategy Learner detail (JPM)

| In-sample (2008–2009) | Out-of-sample (2010–2011) |
|---|---|
| ![](./images/JPM_strategy_learner_2008-01-01.png) | ![](./images/JPM_strategy_learner_2011-12-31.png) |

### Experiment 2 — Impact sensitivity

| Number of trades vs. impact | Normalized portfolio value vs. impact |
|---|---|
| ![](./images/impact_trades.png) | ![](./images/impact.png) |

## What I learned

- **Manual rules generalize surprisingly well**: they are crude but not overfit, so out-of-sample degradation is small.
- **The learner wins in-sample, partially gives it back out-of-sample** — a textbook bias/variance picture, mitigated meaningfully by the bagging layer.
- **Friction matters more than features**: doubling `impact` does more damage to Sharpe than swapping any single indicator.
- The cleanest engineering win was **separating the policy from the executor** — `ManualStrategy` and `StrategyLearner` both emit `{-1000, 0, +1000}` target positions and let the simulator translate those into orders, which makes them trivially comparable.
