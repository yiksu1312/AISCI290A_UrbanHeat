# Spatial early stopping with fixed network settings

Prepared 2026-11-22.

Original trees/grass/shrub vegetation; same A/B features and 1,380 development grids. Network settings, seed and spatial folds match notebook 11; only training duration changes.
Monitor the mean of three inner spatial MAEs. Accept improvements greater than 0.001 C; patience 20; cap 300. Refit a fresh outer-training model for the accepted best duration, then evaluate the outer area once.
Actual computation: 32 fitted networks and 2060 epoch updates. No new network-parameter or patience search.

## Complete outer comparison

| Model | Mean MAE C | Mean RMSE C | Pooled MAE C | Pooled RMSE C |
|---|---:|---:|---:|---:|
| mean | 2.484706 | 3.105385 | 2.507462 | 3.147273 |
| ols_a | 1.909464 | 2.404379 | 1.910563 | 2.420953 |
| ols_b | 1.805416 | 2.297715 | 1.806189 | 2.312927 |
| rf_a | 1.750440 | 2.251247 | 1.750108 | 2.271478 |
| rf_b | 1.749196 | 2.232964 | 1.752272 | 2.250428 |
| nn_a | 1.881459 | 2.418422 | 1.900030 | 2.458882 |
| nn_b | 1.825194 | 2.360094 | 1.829001 | 2.378192 |
| es_a | 1.752932 | 2.227036 | 1.749327 | 2.246044 |
| es_b | 1.806443 | 2.309263 | 1.805263 | 2.318547 |

## All declared contrasts

Negative differences mean lower prediction error, not cooling.

| Candidate - reference | Mean delta MAE C | Mean delta RMSE C | Folds improved | Pooled delta MAE C |
|---|---:|---:|---:|---:|
| es_a - nn_a | -0.128527 | -0.191385 | 2/4 | -0.150703 |
| es_b - nn_b | -0.018751 | -0.050831 | 2/4 | -0.023738 |
| es_b - es_a | +0.053511 | +0.082227 | 1/4 | +0.055936 |
| es_a - ols_a | -0.156532 | -0.177343 | 4/4 | -0.161236 |
| es_b - ols_b | +0.001027 | +0.011548 | 2/4 | -0.000926 |
| es_a - rf_a | +0.002492 | -0.024210 | 2/4 | -0.000781 |
| es_b - rf_b | +0.057247 | +0.076299 | 1/4 | +0.052991 |

## Durations

| Outer fold | Feature set | Selected epoch | Stopping epoch | Stop reason |
|---|---|---:|---:|---|
| 0 | A | 17 | 37 | patience |
| 0 | B | 15 | 35 | patience |
| 1 | A | 44 | 64 | patience |
| 1 | B | 163 | 183 | patience |
| 2 | A | 37 | 57 | patience |
| 2 | B | 103 | 123 | patience |
| 3 | A | 1 | 21 | patience |
| 3 | B | 15 | 35 | patience |

## Interpretation limits and verification

Selected inner errors are tuning diagnostics. Better inner curves or a smaller training/validation gap do not by themselves show improved outer prediction. Inspect every outer fold and both MAE and RMSE.
Three inner models share a common selected epoch. The final outer model is freshly fitted on the full allowed outer training set for that duration; outer targets never choose it. Original inner and outer training prefixes reproduce, and every saved model prediction is checked by a NumPy forward pass.
The network settings were previously tuned for fixed 300-epoch training. Holding them fixed isolates duration for those networks; this is not an optimized search over all early-stopping strategies. Patience, tolerance and cap were fixed before new fitting. One-seed, single-date, repeatedly explored development data do not provide an independent final test or causal cooling evidence.
Final holdout files are excluded. Original model and sensitivity artifacts remain unchanged. No full-development model refit has been performed.
AI assistance: Codex drafted the stopping protocol, notebook, figures and explanation, and ran the checks. Familiar course concepts do not establish independent authorship.

Implementation reference: [MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html).

## Recorded-run interpretation (2026-11-22)

**Overall:** Early stopping improves average outer prediction for both feature sets in this controlled experiment, especially A. It does not improve every region, guarantee optimal stopping, or strengthen the claim that layout consistently helps NN prediction.

| Feature set | Fixed 300 mean MAE C | Early-stopping mean MAE C | MAE improvement | Regions improved |
|---|---:|---:|---:|---:|
| A: no layout | 1.8815 | 1.7529 | 0.1285 C (6.8%) | 2/4 |
| B: original layout | 1.8252 | 1.8064 | 0.0188 C (1.0%) | 2/4 |

Mean RMSE also improves: A changes from 2.4184 to 2.2270 C, and B from 2.3601 to 2.3093 C. Pooled MAE supports the same improvement directions.

**Region dependence matters.** For A, the four early-minus-fixed MAE differences are -0.0809, +0.0553, +0.0258 and -0.5143 C. For B they are -0.0130, +0.0115, +0.0273 and -0.1008 C. Most of the average gain comes from region 3; regions 1 and 2 become worse. A's changes across the other three regions nearly cancel. These are not uniform improvements across the city.

**What happened to overfitting?** At the selected durations, the mean inner training/validation MSE gap is smaller in all eight comparisons. Inner validation MSE is lower in six of eight, but higher for A in outer folds 0 and 3. A smaller gap can partly reflect higher training error; it does not by itself prove better generalization. The outer results above are the separate performance check.

**The rule can stop too early.** A selects epochs 17, 44, 37 and 1; B selects 15, 163, 103 and 15. Every run stops 20 epochs after its accepted best epoch. In A, outer fold 3, the rule selects epoch 1 and stops at 21. Its mean inner MAE is 2.5504 at epoch 1, while the old 300-epoch run later reaches 2.2517. A in fold 0 also misses later improvement. The fixed patience rule does not search all 300 future epochs, and we retain this limitation even though A's outer prediction improves substantially in region 3. No patience, minimum-epoch or seed adjustment was made after observing these results.

**How does it compare with OLS and RF?** ES A beats OLS A in all four outer regions. Its mean MAE (1.7529 C) is close to RF A (1.7504 C): ES A is 0.0025 C worse in that primary metric, but has slightly better mean RMSE and pooled MAE. This does not establish a clear winner. ES B is close to OLS B in MAE (1.8064 versus 1.8054 C; pooled MAE slightly favors ES B), and remains worse on average than RF B (1.7492 C).

**Does original layout help after early stopping?** No average benefit is observed in this run: ES B has MAE 0.0535 C higher than ES A, with only one of four regions better. RMSE and pooled MAE also worsen. The earlier fixed-duration NN had a modest average layout gain, so its direction is sensitive to training duration. The most consistent layout gain still comes from the OLS comparison. None of these differences estimates causal cooling or proves layout is irrelevant in general.

The experiment fitted 32 networks and performed 2,060 epoch updates. Original network settings, A/B columns, seed and spatial IDs stayed fixed. All observed inner and outer training prefixes reproduce notebook 11. The final holdout was not read.

**A short explanation to Daniel:**

> I kept the same network settings and used inner spatial validation to choose when to stop. Early stopping lowered average MAE, especially without layout, but most of the gain came from one region. The no-layout NN is now close to Random Forest. Adding layout did not help the early-stopped NN, so the layout result depends on how the model is trained. The learning curves also show that a fixed patience rule can stop too soon.

This is an exploratory duration experiment on previously examined development data, using one seed and settings originally selected for 300 epochs. It is not a search for the best early-stopping policy or an independent final test. Keep both NN versions and their limitations in the progress report.

