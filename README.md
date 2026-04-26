# Machine Learning for Trading

A portfolio of nine self-contained projects exploring **machine learning, reinforcement learning, and quantitative finance** through the lens of equity trading. Every project starts from raw historical price data and builds up to a complete, evaluated trading system — culminating in a learning-based strategy that beats a buy-and-hold benchmark on out-of-sample data.

> Author: **Maxwell Vaglica**
> All work is my own. Repository structured for portfolio review by hiring teams.

---

## Highlights

- **End-to-end trading pipelines** — from raw daily prices to portfolio P&L curves with commission and market-impact modeling.
- **From-scratch ML implementations** — Decision Trees, Random Trees, Bagging Ensembles, Linear Regression, and tabular Q-Learning (with Dyna planning) all written in NumPy without scikit-learn.
- **Numerical optimization** — Sharpe-ratio maximization with SLSQP under bound and equality constraints.
- **Reinforcement learning** — a Q-Learner that learns to navigate stochastic gridworlds, then is reused as a trading policy.
- **Reproducible experiments** — fixed random seeds, in-sample / out-of-sample splits, and saved plots for every experiment.

---

## Project tour

| # | Project | What it shows | Tech |
|---|---------|---------------|------|
| 1 | [`martingale/`](./martingale) | Monte-Carlo betting simulation; expected value vs. variance under bankroll constraints | NumPy, Matplotlib |
| 2 | [`optimize_something/`](./optimize_something) | Mean-variance portfolio optimization that maximizes Sharpe ratio | SciPy `optimize.SLSQP`, Pandas |
| 3 | [`marketsim/`](./marketsim) | Event-driven market simulator (orders → daily portfolio values) with commission + impact | Pandas |
| 4 | [`assess_learners/`](./assess_learners) | From-scratch supervised learners (DT, RT, Bagging, ensembles), full bias-variance / overfitting study | NumPy |
| 5 | [`defeat_learners/`](./defeat_learners) | Generates adversarial datasets that defeat one model class while another wins — illustrates inductive bias | NumPy |
| 6 | [`qlearning_robot/`](./qlearning_robot) | Tabular Q-Learner with Dyna-Q planning solving stochastic gridworld navigation | NumPy |
| 7 | [`indicator_evaluation/`](./indicator_evaluation) | Five technical indicators (Bollinger %B, Momentum, EMA, PPO, CCI) + a *theoretically-optimal* upper bound | Pandas, Matplotlib |
| 8 | [`strategy_evaluation/`](./strategy_evaluation) | A **manual** rule-based strategy and a **learned** strategy (BagLearner of RTLearners), benchmarked vs. buy-and-hold on JPM, in-sample and out-of-sample | NumPy, Pandas, Matplotlib |
| 9 | [`assess_learners/`](./assess_learners) (deeper dive) | Methodical study of leaf size, RMSE, MAE, R², and training time across DT vs. RT vs. Bagging | NumPy |

Each folder has its own `README.md` with the experiment design, decisions, and result figures.

---

## Quickstart

```bash
git clone <this-repo>
cd ml-trading-strategies

# Option A: pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Option B: conda
conda env create -f environment.yml
conda activate ml-trading
```

Then run any project from inside its own folder, for example:

```bash
cd strategy_evaluation
python testproject.py        # produces /images/* showing manual vs. learned strategy
```

The `data/` directory at the repo root contains the historical daily price CSVs (Adjusted Close + OHLCV) used by every project, indexed by ticker symbol. Each project's `util.py` reads from `../data/` by default — no path configuration required.

---

## Repository layout

```
.
├── data/                       Historical daily price CSVs (ticker-keyed)
├── util.py                     Shared price-loading helpers
├── martingale/                 Project 1 — Monte-Carlo betting study
├── optimize_something/         Project 2 — Mean-variance Sharpe optimization
├── marketsim/                  Project 3 — Event-driven market simulator
├── assess_learners/            Project 4 — From-scratch supervised learners
├── defeat_learners/            Project 5 — Adversarial dataset generation
├── qlearning_robot/            Project 6 — Tabular Q-Learning + Dyna
├── indicator_evaluation/       Project 7 — Technical indicators + TOS upper bound
├── strategy_evaluation/        Project 8 — Manual + learned trading strategy
├── requirements.txt            pip dependencies
├── environment.yml             conda environment
└── LICENSE
```

---

## Engineering notes

- **No black-box ML libraries are used for the learners themselves.** `DTLearner`, `RTLearner`, `BagLearner`, `LinRegLearner`, and `QLearner` are all hand-rolled in NumPy. SciPy and scikit-learn are only used in *baseline-comparison* code (e.g. SLSQP optimizer, `sklearn.tree.DecisionTreeRegressor` as a baseline).
- **Reproducibility.** Random seeds are fixed inside each `testproject.py` / `test_code()` driver, so every figure regenerates identically.
- **Realistic frictions.** All trading experiments include configurable commission + market-impact assumptions, so reported returns are net of frictions.
- **In-sample vs. out-of-sample discipline.** Strategies are trained on 2008-01-01 → 2009-12-31 and evaluated on 2010-01-01 → 2011-12-31, with no leakage.

---

## License

MIT — see [LICENSE](./LICENSE).
