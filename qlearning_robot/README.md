# Project 7 — Q-Learning (with Dyna-Q)

A from-scratch tabular **Q-learner** with optional **Dyna-Q** model-based planning, validated on a navigation task in randomized gridworlds.

## API (`QLearner.py`)

```python
ql = QLearner(
    num_states=100,
    num_actions=4,
    alpha=0.2,    # learning rate
    gamma=0.9,    # discount
    rar=0.5,      # initial random-action rate
    radr=0.99,    # decay per step
    dyna=0,       # number of hallucinated planning updates per real step
    verbose=False,
)

action = ql.querysetstate(s)   # used at the start of an episode
action = ql.query(s_prime, r)  # update Q, ε-greedy choose next action
```

Implementation choices worth flagging:

- **Tabular Q with vectorized argmax** — no neural net; simplicity is the point.
- **ε-greedy with geometric decay** (`rar *= radr`) so exploration cools off.
- **Dyna-Q model**: `T[s, a]` and `R[s, a]` track the *most recently observed* successor and reward (deterministic gridworld assumption). When `dyna > 0`, after each real transition the agent samples `dyna` random previously-visited `(s, a)` pairs and replays the model update. This is essentially "free experience" and dramatically accelerates convergence in sparse-reward environments.

## Test harness (`testqlearner.py`)

Loads a CSV of gridworld walls/goal/start cells from [`testworlds/`](./testworlds), then runs ≤ 500 episodes (each ≤ 10,000 steps) capped by a wall-clock budget.

Run:

```bash
python testqlearner.py
```

It compares total reward across episodes for the basic learner vs. Dyna-Q.

## Headline takeaway

In small gridworlds, **`dyna=200` reaches the optimal policy in roughly 1/3 the real-world steps** of plain Q-learning at the cost of constant-time-per-step planning compute. That trade — *spend cheap CPU to avoid expensive real-world interactions* — is exactly the one that justifies model-based RL whenever environment samples cost real money or time.
