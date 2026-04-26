# Project 1 — Martingale Betting Simulation

A Monte-Carlo study of the **martingale doubling strategy** at an American roulette table. The goal isn't really roulette — it's to use a clean, easy-to-reason-about random process to internalize the gap between *expected* outcomes and *realized* outcomes once a real-world bankroll constraint is added.

## What it does

- Simulates an "episode" of up to 1,000 sequential black-or-red bets at the American roulette win probability (`18/38 ≈ 0.4737`).
- After each loss the bet is doubled; after a win the bet resets to $1.
- An episode terminates at +$80 cumulative winnings or after 1,000 spins.

Two regimes are studied:

1. **Unbounded bankroll** — you can always afford to double. Almost every episode ends a winner.
2. **Bounded bankroll (-$256)** — the doubling chain breaks once you can't afford the next bet.

For each regime the script saves:

- 10 individual episodes (raw paths)
- mean ± std across 1,000 episodes
- median ± std across 1,000 episodes

## Run it

```bash
python martingale.py
```

Outputs land in `images/`.

## Result figures

| Unbounded (10 episodes) | Unbounded (mean ± std, n=1000) | Bounded (mean ± std, n=1000) |
|---|---|---|
| ![10 episodes](./images/10_successive_episodes.png) | ![1000 mean](./images/1000_successive_episodes_mean.png) | ![1000 mean limit](./images/1000_successive_episodes_mean_with_limit.png) |

## Takeaway

When the bankroll is unbounded, the strategy looks almost magical — every episode converges to the +$80 cap. Add a realistic loss limit and the *mean* outcome flips negative because a small fraction of catastrophic ruins (-$256) drag the distribution down. A great visual reminder that **expected value is not the same thing as the modal outcome**, and that risk-of-ruin matters more than win probability for any leveraged strategy.
