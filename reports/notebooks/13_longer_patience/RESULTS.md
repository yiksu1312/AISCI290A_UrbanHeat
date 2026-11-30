# Longer spatial patience: 20 versus 50

Prepared 2026-11-22.

Only patience changes from 20 to 50. Original vegetation, A/B inputs, network settings, seed, scaling, spatial IDs, 0.001 C improvement threshold and 300-epoch cap stay fixed.
Mean MAE across three inner regions chooses a common duration. A fresh outer-training network uses that accepted best epoch before outer evaluation. Selected and stopping epochs are distinct.
Actual computation: 32 networks and 3252 epoch updates. Only one longer patience value was tried; no other new parameter or seed search.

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
| p20_a | 1.752932 | 2.227036 | 1.749327 | 2.246044 |
| p20_b | 1.806443 | 2.309263 | 1.805263 | 2.318547 |
| p50_a | 1.752932 | 2.227036 | 1.749327 | 2.246044 |
| p50_b | 1.795218 | 2.296205 | 1.795484 | 2.308544 |

## All declared contrasts

Negative errors mean better prediction, not cooling.

| Candidate - reference | Mean delta MAE C | Mean delta RMSE C | Better/worse/unchanged folds | Pooled delta MAE C |
|---|---:|---:|---|---:|
| p50_a - p20_a | -0.000000 | +0.000000 | 0/0/4 | +0.000000 |
| p50_b - p20_b | -0.011225 | -0.013058 | 2/0/2 | -0.009779 |
| p50_a - nn_a | -0.128527 | -0.191385 | 2/2/0 | -0.150703 |
| p50_b - nn_b | -0.029976 | -0.063888 | 3/1/0 | -0.033517 |
| p50_b - p50_a | +0.042286 | +0.069169 | 2/2/0 | +0.046157 |
| p50_a - ols_a | -0.156532 | -0.177343 | 4/0/0 | -0.161236 |
| p50_b - ols_b | -0.010198 | -0.001510 | 2/2/0 | -0.010705 |
| p50_a - rf_a | +0.002492 | -0.024210 | 2/2/0 | -0.000781 |
| p50_b - rf_b | +0.046022 | +0.063241 | 1/3/0 | +0.043212 |

## Durations

| Fold | Set | Selected 20 | Selected 50 | Stopped 20 | Stopped 50 | Inner MAE 20 | Inner MAE 50 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | A | 17 | 17 | 37 | 67 | 2.023079 | 2.023079 |
| 0 | B | 15 | 15 | 35 | 65 | 1.828064 | 1.828064 |
| 1 | A | 44 | 44 | 64 | 94 | 1.721979 | 1.721979 |
| 1 | B | 163 | 191 | 183 | 241 | 1.788174 | 1.783936 |
| 2 | A | 37 | 37 | 57 | 87 | 1.796176 | 1.796176 |
| 2 | B | 103 | 193 | 123 | 243 | 1.882234 | 1.860937 |
| 3 | A | 1 | 1 | 21 | 51 | 2.550433 | 2.550433 |
| 3 | B | 15 | 15 | 35 | 65 | 2.141433 | 2.141433 |

## Scope and verification

New training prefixes reproduce fixed-300 and patience-20 histories. An unchanged selected epoch must reproduce the previous outer predictions. All training-only scalers, spatial IDs and saved NumPy predictions are checked.
Inner MAE selects duration. Better inner error, extra waiting or a later checkpoint does not guarantee better outer prediction. Faint future tails are diagnostic records loaded after stopping, never a way to choose a future checkpoint.
This is a single-rule follow-up on repeatedly explored development data, not an independent test, globally optimal patience search or causal cooling estimate. Single-date labels, spatial dependence and one seed remain limitations.
Prior artifacts remain unchanged. The final holdout is excluded and no final all-development refit occurs.
AI assistance: Codex drafted the protocol, code, checks, figures and interpretation. Course familiarity does not establish independent authorship.

## Recorded-run interpretation (2026-11-22)

**Overall:** Increasing patience from 20 to 50 gives a small prediction improvement for B, no change for A, and does not fix the two previously identified A cases that missed later inner improvement. More waiting is not the same as selecting a different model.

| Feature set | Patience 20 mean MAE C | Patience 50 mean MAE C | Change | Better / worse / unchanged regions |
|---|---:|---:|---:|---:|
| A: no layout | 1.7529 | 1.7529 | 0 | 0 / 0 / 4 |
| B: original layout | 1.8064 | 1.7952 | -0.0112 C (0.62% improvement) | 2 / 0 / 2 |

These are equal-fold outer-validation MAEs. B's mean RMSE also improves, from 2.3093 to 2.2962 C, and pooled MAE from 1.8053 to 1.7955 C. A's predictions and errors reproduce the patience-20 result; differences around 1e-16 in saved arithmetic are floating-point roundoff, not a scientific change.

**Only two of eight selected models change.** For B in outer fold 1, the selected duration moves from 163 to 191 epochs, and outer MAE improves by 0.0065 C. For B in fold 2 it moves from 103 to 193 epochs, and outer MAE improves by 0.0384 C. Both later choices occur after the old patience-20 stopping points. B folds 0 and 3 still select epoch 15. All four A selections remain 17, 44, 37 and 1. The six unchanged selections reproduce the earlier outer predictions.

**Did this fix the previously missed A improvements? No.** A in fold 0 now stops at 67 rather than 37, but still selects epoch 17, with inner MAE 2.0231 C. The saved 300-epoch curve later reaches 1.9137 C. A in fold 3 now stops at 51 rather than 21 but still selects epoch 1, with inner MAE 2.5504 C; the saved epoch-300 value is 2.2517 C. Those later values are diagnostic hindsight, not information used to select this run's checkpoint. Patience 50 still expires before recovery in these cases.

**Prediction context:** Patience-50 B is slightly better on average than fixed-300 B (1.8252 C) and OLS B (1.8054 C), but remains worse than RF B (1.7492 C). Against OLS B, two regions improve and two worsen; mean RMSE differs by only about 0.0015 C. A remains close to RF A in mean MAE, with different rankings on RMSE and pooled MAE. These small differences do not establish a universal best model.

**Layout conclusion:** With patience 50, B still has higher average MAE than A, by 0.0423 C; two regions improve and two worsen. RMSE and pooled MAE also favor A. This run therefore does not establish a robust NN layout benefit, and it does not estimate causal cooling. OLS remains the comparison with the most consistent regional layout gain.

The run fits 32 networks and uses 3,252 epoch updates, compared with 2,060 updates for the previous controlled patience-20 run. The extra 1,192 updates change only two selected models. All settings except patience remain fixed, and the original training paths and unchanged outer predictions are verified. No new patience sweep, minimum-duration rule, seed search or final holdout evaluation was performed.

**A short explanation to Daniel:**

> I increased patience from 20 to 50 and kept everything else fixed. It allowed two layout models to train longer and slightly reduced their prediction error. The no-layout models did not change, and the two previously missed late improvements were still missed. So extra patience helped a little, but it did not fully solve premature stopping or make layout consistently useful for the neural network.

This was a predeclared follow-up after repeated development-data exploration, not an independent final test or a search for optimal patience. Retain all three NN variants and their limitations. The result does not automatically choose a final training policy.

