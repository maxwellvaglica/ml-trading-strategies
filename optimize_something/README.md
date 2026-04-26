# Project 2 — Sharpe-Maximizing Portfolio Optimization

Given a basket of tickers and a date range, find the **portfolio weights that maximize the Sharpe ratio** subject to:

- weights sum to 1 (fully invested)
- weights are bounded to `[0, 1]` (long-only, no leverage)

## How it works

`optimization.py::optimize_portfolio` does the following:

1. Loads adjusted-close prices for the requested tickers from `../data/`, forward/back-filling missing days.
2. Defines `get_sharpe_ratio(allocs, prices)` — normalizes prices, builds the daily portfolio value, computes the annualized Sharpe ratio (`√252 · μ_daily / σ_daily`), and returns its negation so we can *minimize*.
3. Calls `scipy.optimize.minimize` with the SLSQP method, bounds `[0, 1]` per weight, and the equality constraint `sum(weights) == 1`.
4. Reports cumulative return, mean / std of daily returns, the achieved Sharpe ratio, and (optionally) saves a normalized portfolio-vs-SPY plot.

## Run it

```bash
python optimization.py
```

The default test runs on `IBM, X, GLD, JPM` from 2008-06-01 to 2009-06-01 and saves `images/Figure1.png`.

## Result figure

![Optimized portfolio vs. SPY](./images/Figure1.png)

## Why it's interesting

This is the simplest convex-ish version of modern portfolio theory: a single-objective constrained optimization with a closed-form gradient that SciPy handles in a few iterations. The interesting bit is wiring it correctly — most subtle bugs happen at the normalization step or in confusing absolute vs. percentage daily returns. Getting the same allocations as a closed-form mean-variance solver was a useful sanity check.
