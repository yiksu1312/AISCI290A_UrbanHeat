# Random Forest A/B: nested spatial development CV

Final holdout: NOT evaluated. No global final RF parameter choice or all-development refit yet.
RF parameters were selected separately for A and B using three inner spatial folds.
Reported scores below come from the four outer validation regions, not the inner tuning folds.

| Model | Mean outer MAE (C) | Fold MAE SD | Mean outer RMSE (C) | Pooled OOF MAE (C) |
|---|---:|---:|---:|---:|
| Training mean | 2.4847 | 0.3720 | 3.1054 | 2.5075 |
| OLS A | 1.9095 | 0.2855 | 2.4044 | 1.9106 |
| OLS B | 1.8054 | 0.2434 | 2.2977 | 1.8062 |
| RF A | 1.7504 | 0.2845 | 2.2512 | 1.7501 |
| RF B | 1.7492 | 0.2596 | 2.2330 | 1.7523 |

RF mean paired MAE difference (B - A): -0.0012 C.
RF B has lower MAE in 2 of 4 folds.

Eight candidate settings per feature set per outer fold, 200 trees per fit, fixed seed 42.
Budget: 4 outer folds x 2 feature sets x (8 candidates x 3 inner folds + 1 refit) = 200 fits.
Both inner and outer folds retain 300 m training gaps. No scaling or imputation is fitted.
A/B share rows, targets, candidate grid, seed, trees per fit, and scoring rules. Selected settings may differ.
max_features uses the same fraction of columns; its absolute number differs between 7-column A and 10-column B.
Equal-weight fold averages and per-grid pooled OOF scores answer different weighting questions.
Fold SD is descriptive, not a confidence interval. Results cover one scene, these regions and this modest search grid.
Prediction improvement does not measure causal cooling. Low-confidence land-cover labels remain a limitation.
