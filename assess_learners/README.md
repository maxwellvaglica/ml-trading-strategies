# Project 4 — Supervised Learners from Scratch

A from-scratch implementation of five regression learners and an experimental harness for comparing them. Nothing is imported from `scikit-learn`; the trees, bags, and meta-learner are all hand-rolled with NumPy.

## Learners

| File | Learner | Notes |
|------|---------|-------|
| `LinRegLearner.py` | Linear regression | Closed-form least squares baseline. |
| `DTLearner.py` | Decision tree (CART-style) | Best-feature split chosen by **|correlation| of feature vs. target**; ties broken by feature index. Leaf size configurable. |
| `RTLearner.py` | Random tree | Same recursion as `DTLearner` but the splitting feature is chosen *uniformly at random* — fast to fit and a strong base learner for bagging. |
| `BagLearner.py` | Bagging meta-learner | Generic over any learner class; trains `bags` bootstrap samples and averages predictions. |
| `InsaneLearner.py` | Bag of bags | 20 bagged `LinRegLearner`s — included for the "is more model better?" experiment. |

All learners share the same minimal API:

```python
learner = DTLearner(leaf_size=5, verbose=False)
learner.add_evidence(X_train, y_train)
y_hat = learner.query(X_test)
```

## Internal data structure

`DTLearner` and `RTLearner` represent each tree as a single 2-D NumPy array with one row per node and four columns: `[feature_index, split_value, left_child_offset, right_child_offset]`. Leaves are encoded with `feature_index = -1` and the predicted value stored in `split_value`. This avoids Python-object overhead and lets `query()` walk the tree with a tight while-loop.

## Experiments (`testlearner.py`)

Run with:

```bash
python testlearner.py Data/Istanbul.csv
```

Generates four figures into `images/`:

1. **Overfitting curve for `DTLearner`** — in-sample vs. out-of-sample RMSE as a function of `leaf_size`. Classic U-curve: overfit when leaves are tiny, underfit when huge.
2. **Bagging tames overfitting** — same sweep but for a `BagLearner` of 20 `DTLearner`s. The in-sample/out-of-sample gap collapses dramatically.
3. **DT vs. RT — MAE & R²** — random feature selection trains an order of magnitude faster and barely loses on accuracy at moderate ensemble sizes.
4. **DT vs. RT — training-time scaling** — wall-clock vs. `leaf_size`, illustrating why "fast and almost as good" beats "slow and slightly better" in practice.

## Result figures

| Overfitting (DT) | Bagged DT |
|---|---|
| ![](./images/DTLearner_RMSE_vs_Leaf_Size.png) | ![](./images/BagLearner_RMSE_vs_Leaf_Size.png) |

| DT vs. RT — MAE | DT vs. RT — R² | DT vs. RT — training time |
|---|---|---|
| ![](./images/RTLearner_vs_DTLearner_MAE.png) | ![](./images/RTLearner_vs_DTLearner_r_squared_statistic.png) | ![](./images/RTLearner_vs_DTLearner_Tree_Build_Time.png) |

## Headline takeaways

- **Tree depth ≈ overfit knob**: `leaf_size` is the simplest, most reliable way to dial bias/variance.
- **Bagging is essentially free variance reduction**: at the same depth, a 20-tree bag delivers most of the gains a hyperparameter search would.
- **Information-gain isn't always worth it**: random splits get most of the predictive power for a fraction of the training cost — useful when you actually need to retrain in production.
