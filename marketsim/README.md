# Project 3 — Event-Driven Market Simulator

A small, dependency-light **market simulator** that consumes a CSV of orders and replays them against historical prices to produce a daily portfolio-value series. This is the harness reused by every later trading-strategy project in the repo.

## Inputs

An orders CSV with columns:

| Date | Symbol | Order | Shares |
|------|--------|-------|--------|
| 2011-01-10 | AAPL | BUY | 1500 |
| 2011-01-13 | AAPL | SELL | 1500 |
| ... |

Sample order files are in [`orders/`](./orders).

## What `compute_portvals` does

Given an orders file, a starting cash balance, a per-trade `commission`, and a per-trade `impact` (basis-point slippage applied to the trade notional):

1. Loads adjusted-close prices for every traded symbol over the date range.
2. Forward/back-fills missing prices.
3. Walks forward through the orders, updating cash and per-symbol share counts on each fill.
4. Charges `commission + impact * notional` on every trade.
5. Returns a daily portfolio value series = `Σ shares * price + cash`.

## Run it

```python
from marketsim import compute_portvals
portvals = compute_portvals(
    orders_file="orders/orders-01.csv",
    start_val=1_000_000,
    commission=9.95,
    impact=0.005,
)
print(portvals.tail())
```

## Why it matters

It's the *evaluation harness* that lets every later strategy report numbers under realistic frictions instead of free-money assumptions. A learned strategy that beats buy-and-hold gross of cost but loses to it net of cost is no strategy at all — this simulator is what makes that distinction visible.
