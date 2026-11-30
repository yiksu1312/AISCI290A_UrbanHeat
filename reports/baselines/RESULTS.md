# First baseline results

Development spatial CV only. Final holdout: NOT evaluated.
Four geographic folds use the previously fixed 300 m training gaps.
No tuning, feature selection, or refit on all development data was performed.

| Model | Mean fold MAE (C) | Fold MAE SD (C) | Mean fold RMSE (C) | Pooled OOF MAE (C) |
|---|---:|---:|---:|---:|
| Training-mean baseline | 2.4847 | 0.3720 | 3.1054 | 2.5075 |
| OLS A: 7 features | 1.9095 | 0.2855 | 2.4044 | 1.9106 |
| OLS B: 10 features | 1.8054 | 0.2434 | 2.2977 | 1.8062 |

Mean paired fold delta MAE (B - A): -0.1040 C.
B improves MAE in 4 of 4 folds.

The primary average weights each fold equally. Pooled OOF scores weight each grid equally; unequal fold sizes make these differ.
Fold SD describes geographic variation, not a confidence interval. The four fits have overlapping training data.
Coefficients describe conditional associations, not causal cooling effects.
The mean baseline ignores X and uses only each fold's training y. OLS fits squared error; MAE is its evaluation metric.
StandardScaler is fitted inside each fold's Pipeline. Unregularized OLS does not generally need scaling for predictive equivalence; it provides a consistent preprocessing pattern for later models.
