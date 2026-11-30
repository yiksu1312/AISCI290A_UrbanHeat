# Crop-inclusive layout: predictive sensitivity

Prepared 2026-11-22. Same 1,380 development grids and four spatial folds.

A = seven controls. B = A plus original layout. C = A plus crop-inclusive layout. The _crop sets also include crop fraction as a control.
Primary: equal-fold mean MAE. Negative candidate-minus-reference errors mean better prediction, not cooling.

## Complete scores

| Model | Features | Columns | Mean MAE C | Mean RMSE C | Pooled MAE C |
|---|---|---:|---:|---:|---:|
| OLS | A | 7 | 1.909464 | 2.404379 | 1.910563 |
| OLS | B | 10 | 1.805416 | 2.297715 | 1.806189 |
| OLS | C | 10 | 1.843050 | 2.345239 | 1.844092 |
| OLS | A_crop | 8 | 1.891727 | 2.418529 | 1.891646 |
| OLS | B_crop | 11 | 1.801167 | 2.322090 | 1.801675 |
| OLS | C_crop | 11 | 1.829612 | 2.362839 | 1.829835 |
| RF | A | 7 | 1.750440 | 2.251247 | 1.750108 |
| RF | B | 10 | 1.749196 | 2.232964 | 1.752272 |
| RF | C | 10 | 1.739700 | 2.243241 | 1.738274 |
| RF | A_crop | 8 | 1.729653 | 2.225105 | 1.730459 |
| RF | B_crop | 11 | 1.723739 | 2.213700 | 1.726926 |
| RF | C_crop | 11 | 1.729894 | 2.220177 | 1.730874 |

## Declared contrasts

| Model | Candidate - reference | Mean delta MAE C | Mean delta RMSE C | Folds with lower MAE | Pooled delta MAE C |
|---|---|---:|---:|---:|---:|
| OLS | B - A | -0.104048 | -0.106664 | 4/4 | -0.104373 |
| OLS | C - A | -0.066414 | -0.059140 | 4/4 | -0.066470 |
| OLS | C - B | +0.037634 | +0.047524 | 1/4 | +0.037903 |
| OLS | B_crop - A_crop | -0.090559 | -0.096440 | 4/4 | -0.089971 |
| OLS | C_crop - A_crop | -0.062115 | -0.055690 | 4/4 | -0.061810 |
| OLS | C_crop - B_crop | +0.028445 | +0.040750 | 1/4 | +0.028161 |
| RF | B - A | -0.001244 | -0.018283 | 2/4 | +0.002164 |
| RF | C - A | -0.010740 | -0.008005 | 2/4 | -0.011833 |
| RF | C - B | -0.009496 | +0.010277 | 3/4 | -0.013997 |
| RF | B_crop - A_crop | -0.005914 | -0.011406 | 2/4 | -0.003532 |
| RF | C_crop - A_crop | +0.000241 | -0.004928 | 2/4 | +0.000415 |
| RF | C_crop - B_crop | +0.006155 | +0.006478 | 3/4 | +0.003947 |

## Design and scope

The RF search has the same eight candidates and 200 trees as before, with three inner spatial folds inside each outer training subset. All six feature sets receive 100 RF fits. OLS has 24 fits; total fitting count is 624.
Every individual original OLS A/B and RF A/B prediction reproduces. Original RF candidate scores, inner-fold scores and selected settings reproduce. The same development targets and validation IDs are used throughout.
The crop-control block helps distinguish explicit crop-amount information from the additional layout columns, but it does not prove a causal spatial-layout effect. Correlated features and model form still matter.
This follows earlier development-data exploration. All definitions and seeds were fixed for this run; no statistical significance or independent final-test claim is made.
Source labels, original data and model reports remain unchanged. The final holdout is not read, and no model is refitted on all development data.
Saved outputs include every outer prediction, outer score, inner candidate score, parameter choice, OLS coefficient, split ID and protocol.

AI disclosure: Codex drafted the protocol, implementation, figures and explanations, and executed the checks. Student review does not imply independent authorship.

## Recorded-run interpretation (2026-11-22)

Read the two comparisons separately: **new layout versus no layout**, and **new layout versus original layout**. Lower MAE is better. These are averages of the same four outer spatial folds.

| Controls | Model | No layout | Original layout | Crop-inclusive layout |
|---|---|---:|---:|---:|
| Original seven | OLS | 1.9095 | 1.8054 | 1.8431 |
| Original seven | RF | 1.7504 | 1.7492 | 1.7397 |
| Also crop fraction | OLS | 1.8917 | 1.8012 | 1.8296 |
| Also crop fraction | RF | 1.7297 | 1.7237 | 1.7299 |

All entries are mean-fold MAE in degrees Celsius. Use the full saved tables for unrounded results and RMSE.

**OLS:** Crop-inclusive layout reduces MAE by 0.0664 C against no layout, improving all four folds. However, it is 0.0376 C worse than original layout, with only one fold better. With crop fraction controlled, the new layout still improves all four folds against no layout (0.0621 C), but original layout remains better by 0.0284 C. RMSE and pooled MAE support these directions. Layout adds predictive information for this linear model, but the broader definition does not improve on the original definition here.

**RF:** With the original seven controls, the new layout improves mean MAE by 0.0107 C against no layout, with two folds better and two worse. Against original layout it improves MAE by 0.0095 C, with three folds better; however, mean RMSE becomes 0.0103 C worse. The small MAE gain is not consistent across all regions and metrics.

**After also controlling crop fraction, RF has essentially no additional MAE gain from the new layout:** C_crop - A_crop = +0.000241 C, with two folds better and two worse. Mean RMSE improves slightly (0.0049 C), while pooled MAE also becomes slightly worse. C_crop is 0.0062 C worse in mean MAE than B_crop. Although three folds improve in that latter comparison, fold 1 worsens by 0.0530 C, outweighing the smaller gains elsewhere. Counting improved folds alone would miss this result.

The crop-control comparison is consistent with crop-amount information explaining part of the small initial RF gain. It does not establish the mechanism: features are correlated, RF is retuned for each set, and model form matters. We should report both control blocks and both layout definitions rather than call crop-inclusive layout a better replacement.

**What this supports:** Layout contributes predictive information to OLS on these development regions, including when crop fraction is controlled. This run does not show a consistent extra RF MAE benefit from crop-inclusive layout. It does not identify a layout intervention that causes cooling, establish label accuracy, or supply independent final-test evidence. All 1,380 grids were retained, including 81 crop-only grids; all 24 OLS design matrices had full column rank and no constant predictors. The final 308-grid holdout was not read.

**A short explanation to Daniel:**

> I repeated the comparison after counting crops as vegetation. I kept the same grids and spatial folds. The new layout helps OLS compared with no layout, but the original layout works better. Random Forest shows only a small MAE gain, and that gain disappears when crop coverage is included separately. So the broader definition does not give a clear predictive advantage. These are development-validation results, not causal cooling effects.

