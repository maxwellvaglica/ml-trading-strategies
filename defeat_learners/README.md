# Project 5 — Adversarial Datasets for Learners

The premise is simple and instructive: **construct two synthetic datasets** so that on one a `LinRegLearner` decisively beats a `DTLearner`, and on the other the opposite is true.

This is a great way to internalize the inductive bias of each model.

## What the script generates

`gen_data.py` returns `(X, y)` matrices with at least 10 samples and ≥2 features:

- **`best_4_lin_reg(seed)`** — produces a dataset that is **linear in `X`** (with bounded Gaussian noise). Linear regression nails it in one shot; an axis-aligned tree has to approximate the linear surface with many staircase splits.
- **`best_4_dt(seed)`** — produces a dataset with **non-linear, threshold-style structure** (e.g. an XOR-flavored interaction and a step function). The tree carves it up cleanly while linear regression averages everything.

Seeds are accepted so the construction is reproducible.

## Test harness

`testbest4.py` builds each dataset, trains `LinRegLearner` and `DTLearner(leaf_size=1)` on the same train split, and reports out-of-sample RMSE for each:

```bash
python testbest4.py
```

Expected ordering:

- `best_4_lin_reg` → `RMSE(LinReg) ≪ RMSE(DT)`
- `best_4_dt`      → `RMSE(DT) ≪ RMSE(LinReg)`

## Why I like this exercise

Most ML coursework asks you to make a model fit data. This one asks you to **make data fit a model** — which forces you to put the inductive bias into words and then into code. After this exercise, the question "why isn't a tree appropriate here?" stops being abstract.
