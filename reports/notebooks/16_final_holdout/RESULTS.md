# Final Frozen-Model Holdout Evaluation

AI SCI 290A Project 2. Evaluated November 30, 2026.

All models use the same 308 eligible holdout grids. Scores are final-test results; the fitted models come from notebook 15.

| Model | Holdout MAE (C) | Holdout RMSE (C) | Mean residual (C) |
|---|---:|---:|---:|
| Mean baseline | 2.5533 | 3.1636 | -2.1311 |
| OLS A | 2.2445 | 2.8229 | -2.1164 |
| OLS B | 2.0886 | 2.6524 | -1.9218 |
| RF A | 2.8010 | 3.2596 | -2.7359 |
| RF B | 2.7218 | 3.1902 | -2.6480 |
| NN A | 2.7667 | 3.3243 | -2.6630 |
| NN B | 2.5968 | 3.1065 | -2.4609 |

## Recorded final-test findings (November 30, 2026)

**Main finding:** Adding layout lowers both MAE and RMSE for all three model families on this reserved region. The gains are modest and vary across grids.

| Model family | MAE B - A (C) | MAE reduction | RMSE B - A (C) | Grids improved / worsened |
|---|---:|---:|---:|---:|
| OLS | -0.1558 | 6.94% | -0.1704 | 192 / 116 |
| Random Forest | -0.0791 | 2.82% | -0.0693 | 229 / 79 |
| Neural network | -0.1699 | 6.14% | -0.2178 | 160 / 148 |

**Best absolute prediction:** OLS B has the lowest holdout MAE (2.089 C) and RMSE (2.652 C) among the seven frozen models. This is a result for this test area, not a universal model ranking.

**A meaningful limitation:** The mean baseline has MAE 2.553 C. Both RF versions and both NN versions have higher MAE than that baseline here. NN B does beat the baseline on RMSE (3.107 versus 3.164 C). Improving B relative to A does not automatically make that family the strongest predictor.

**Read the residual maps:** Every model has a negative average residual, from -2.736 to -1.922 C. Many of the hottest cells in the larger southern cluster are underpredicted. The holdout mean LST is 44.987 C, compared with the saved development-target mean of 42.856 C, a difference of 2.131 C. This describes a test/development difference; it does not identify the cause of the prediction errors.

**Read the layout-change maps:** OLS improves 192 of 308 grids, RF 229, and NN 160. RF's changes are generally small. The NN has a mixed spatial pattern: its average gain does not mean most locations improve by the same amount. These counts are descriptive, without an independence or statistical-significance claim.

**Research-question answer:** The reserved-area result supports some additional predictive information from layout in this experiment. Across the earlier development comparisons and this final test, OLS has the most consistent evidence of benefit. The results do not show that one physical vegetation arrangement will cause cooling, or that layout will help every city, date, or model.

**Protocol and verification:** All 308 eligible rows were kept, all seven models were reported, and no parameters, scalers, epochs, or model files were changed. No new model was fitted. The 405 protected earlier files, including holdout data and model files, were unchanged. The overview map shows all geometry-defined roles, including three cells excluded earlier by the fixed quality rules; the temperature and error maps show only the 308 eligible test cells.

**Presentation summary:** I evaluated all seven frozen models on the same 308 unseen grids. Adding layout reduced prediction error for OLS, Random Forest, and the neural network in this region. OLS with layout performed best overall. However, underprediction remains, and the RF and NN MAEs are worse than the mean baseline, so I would report both the improvements and the limitations.

## Figures

- [Model comparison](holdout_model_comparison.png)
- [Location and observed temperature](holdout_location_and_temperature.png)
- [Seven-model residual maps](holdout_residual_maps.png)
- [Layout error-change maps](holdout_layout_change_maps.png)

AI assistance: Codex drafted and executed the evaluation, generated the maps, and checked the results.
