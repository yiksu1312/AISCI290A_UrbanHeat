# Small neural network: original vegetation definition

Prepared 2026-11-22.

Original tree/grass/shrub vegetation. Same 1,380 development grids and four outer spatial folds; 300 m gaps.
A: original seven controls. B: A plus original three layout metrics. Crops are not added to the vegetation mask or controls.

## Complete prediction comparison

| Model | Mean-fold MAE C | Mean-fold RMSE C | Pooled MAE C | Pooled RMSE C |
|---|---:|---:|---:|---:|
| mean | 2.484706 | 3.105385 | 2.507462 | 3.147273 |
| ols_a | 1.909464 | 2.404379 | 1.910563 | 2.420953 |
| ols_b | 1.805416 | 2.297715 | 1.806189 | 2.312927 |
| rf_a | 1.750440 | 2.251247 | 1.750108 | 2.271478 |
| rf_b | 1.749196 | 2.232964 | 1.752272 | 2.250428 |
| nn_a | 1.881459 | 2.418422 | 1.900030 | 2.458882 |
| nn_b | 1.825194 | 2.360094 | 1.829001 | 2.378192 |

## All declared contrasts

Negative error differences mean better prediction, not cooling.

| Candidate - reference | Mean delta MAE C | Mean delta RMSE C | Folds with lower MAE | Pooled delta MAE C |
|---|---:|---:|---:|---:|
| nn_b - nn_a | -0.056265 | -0.058328 | 2/4 | -0.071029 |
| ols_b - ols_a | -0.104048 | -0.106664 | 4/4 | -0.104373 |
| rf_b - rf_a | -0.001244 | -0.018283 | 2/4 | +0.002164 |
| nn_a - ols_a | -0.028005 | +0.014042 | 3/4 | -0.010532 |
| nn_b - ols_b | +0.019778 | +0.062378 | 2/4 | +0.022812 |
| nn_a - rf_a | +0.131019 | +0.167175 | 1/4 | +0.149923 |
| nn_b - rf_b | +0.075998 | +0.127130 | 1/4 | +0.076729 |

## Design and limitations

One ReLU hidden layer with 8 or 16 units; Adam; eight width/alpha/learning-rate candidates. Each network has a fresh RNG seeded 42 and 300 fixed epochs. X and y scalers use only that fit's training rows.
Same three inner spatial folds as RF. Select lowest final-epoch mean inner MAE, then refit on outer training and score outer validation once. No random early stopping, epoch selection or new seed search.
200 fitted networks (100 per A/B) and 60,000 partial_fit epoch updates; same search/fitting count as RF, not equal runtime or capacity. No extra fits are required for learning curves. Saved OLS/RF results are verified and reused.
Learning curves use actual full-subset prediction MSE in Celsius squared, excluding regularization. The separately saved optimizer objective uses scaled targets. Shaded ranges describe three inner regions, not uncertainty intervals. Selected-candidate curves are tuning diagnostics, not independent evaluation.
This is a small, single-seed, fixed-duration experiment after prior development exploration. It does not prove convergence, the best possible NN, statistical significance or a causal cooling effect. Source-label uncertainty, single-date LST and spatial dependence remain.
Original artifacts remain unchanged. Final holdout access is excluded; there is no all-development final refit. The final one-file Python integration remains pending.
AI assistance: Codex drafted the protocol, code, figures and explanations and executed verification. Course exposure is distinct from independent authorship.

Implementation reference: [scikit-learn MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html).

## Recorded-run interpretation (2026-11-22)

**Original vegetation definition is retained:** trees, grass and shrub. A has seven controls; B adds the original three layout metrics. The crop-inclusive sensitivity remains separately documented in notebook 10.

| Model family | A: no layout, MAE C | B: original layout, MAE C | B - A MAE C | Folds improved by layout |
|---|---:|---:|---:|---:|
| OLS | 1.9095 | 1.8054 | -0.1040 | 4/4 |
| Random Forest | 1.7504 | 1.7492 | -0.0012 | 2/4 |
| Small neural network | 1.8815 | 1.8252 | -0.0563 | 2/4 |

These are equal-fold mean outer-validation MAEs, not final-test scores. The training-mean baseline has MAE 2.4847 C. All model families outperform that simple baseline on average.

**Does layout help this NN?** On average, yes: MAE falls by 0.0563 C (about 3.0%), mean RMSE falls from 2.4184 to 2.3601 C, and pooled MAE falls from 1.9000 to 1.8290 C. However, fold changes are -0.1579, +0.0895, +0.0208 and -0.1775 C. Regions 0 and 3 improve, while 1 and 2 worsen. Layout therefore gives a region-dependent gain, not a consistent improvement across all four regions.

**Is NN the strongest model here?** No. With layout, NN's mean MAE is 0.0198 C worse than OLS and 0.0760 C worse than RF; its RMSE is also higher. Without layout, NN has slightly lower MAE than OLS (by 0.0280 C), but slightly higher RMSE. RF has the lowest average MAE and RMSE for both A and B in this comparison. RF's A/B MAE difference is very small, and pooled MAE slightly favors RF A. The evidence does not establish that RF B is meaningfully better than RF A.

**What do the learning curves show?** Training error falls strongly, but several inner validation curves flatten or rise and vary across regions. For example, the selected B network for outer fold 3 has an inner-region-0 validation MSE of 19.6984 C squared at epoch 300, compared with its descriptive minimum of 9.9210 at epoch 13, while final training MSE is 1.9410. This is compatible with overfitting and difficult spatial transfer; it does not establish a single cause. All eight panels and all 24 selected inner curves are retained. We did not change the fixed 300-epoch rule after seeing these curves.

**What can we say about the research question?** Original layout provides the most consistent extra predictive information for OLS, a smaller and region-dependent gain for this NN, and very little MAE improvement for RF. This is model-dependent evidence about prediction. It does not identify which physical layout change would cause cooling.

The run uses one seed, two small widths and a limited search. It does not show that every NN is worse than RF, or that 300 epochs is optimal. Candidate selection stays inside the outer training data. These are exploratory development results after earlier analyses; the final holdout remains unopened.

**A short explanation to Daniel:**

> I added a small neural network with one hidden layer. I tuned the same eight settings for both feature sets using inner spatial validation, and kept the outer regions unchanged. Adding layout reduced the NN's average MAE by about 0.056 degrees, but only two of four regions improved. Random Forest still had the lowest average error. The real learning curves show some overfitting, so I would not claim this is the best possible NN or a causal cooling result.

A possible later experiment is an explicitly specified inner-spatial stopping rule or stronger regularization, assessed on the same outer protocol with its additional search budget reported. That is not performed in this first NN experiment, and the outer results must not retrospectively choose its stopping epoch.

