# Notebook learning sequence

Start with [00_Project_Overview.ipynb](00_Project_Overview.ipynb), then read 01-13 in order. Select the project `.venv/Scripts/python.exe` kernel in VS Code.

All explanations, comments, figures, and exercises are in English. Key formulas and training loops are visible in code cells. Each notebook supports Restart Kernel > Run All using cached local data. Notebook 03 recalculates development features; notebook 05 runs all 200 RF fits, taking about 64 seconds in the recorded verification run.

Course foundations include pandas selection/filtering, NumPy, loops, X/y, fit/predict, MAE, Pipeline, and CV. Project extensions include remote-sensing QA, projection, rasters, overlap areas, connected patches, spatial gaps, and matching.

Outputs are in `reports/notebooks/`; original data and earlier reports are retained. All seven notebooks previously passed a fresh-kernel run, totaling 58 code cells. Translation preserved every code cell and output. During execution verification, 120 protected originals were unchanged and final-holdout access was blocked.

`_support/` contains Codex maintenance tools. **Do not rerun build_notebooks.py over your later notebook notes or edits.** To verify your updated notebooks from the project root:

```powershell
.\.venv\Scripts\python.exe notebooks/_support/verify_notebooks.py
```

Continue with `.ipynb` now and consolidate a final `.py` after completing the research. The existing `src/` and `run.py` retain GIS utilities and script reproduction.

## Reliability extension: notebook 07

[07_Layout_Reliability_Check.ipynb](07_Layout_Reliability_Check.ipynb) adds 11 executed code cells and three embedded plots. It verifies original labels, confidence and layout for all 629 vegetated grids, then reports 48 quality/coverage sensitivity combinations. Read sections 1-3 first for the definitions and pixel calculations.

The new notebook passed a fresh-kernel run with holdout-file access blocked and 120 protected original files unchanged. Together, notebooks 00-07 now contain 69 executed code cells. This is a separate diagnostic analysis; earlier model and matching reports remain unchanged.

## Reference imagery extension: notebook 08

[08_Reference_Image_Review.ipynb](08_Reference_Image_Review.ipynb) contains eight executed code cells and four comparison figures. All eight fixed grid locations have a historical aerial image and same-date Sentinel-2 RGB. The notebook distinguishes visual observations from confirmed labels and explains why the treatment of crops matters.

The first run downloaded 16 image crops. The final run used the verified cache with external Python socket access and final-holdout file access blocked. All 137 protected original/data-reference files were unchanged, and the student review CSV was preserved byte-for-byte. Notebooks 00-08 now have 77 executed code cells.

To verify only this cached review:

```powershell
.\.venv\Scripts\python.exe notebooks/_support/verify_notebooks.py --start 08 --offline
```

Start with sections 1 and 3 to understand the dates and white-square boundaries, then review pair 1 in section 4. The student review sheet is in `reports/notebooks/08_reference_review/student_image_review.csv`. Leave its completion status unchanged until you have personally reviewed the images.

## Definition sensitivity: notebook 09

[09_Vegetation_Definition_Sensitivity.ipynb](09_Vegetation_Definition_Sensitivity.ipynb) adds 13 executed code cells and three figures. It compares two vegetation masks on the fixed 629-grid cohort, audits the original pairs, and rematches under the same rules. All 96 sensitivity combinations and all four spatial regions remain in the saved outputs, including empty subsets.

Read section 2 for the mask calculation, section 4 for fixed-pair eligibility, and the recorded-run interpretation for pair 3's concrete example. The original-definition pair IDs and all 48 notebook 07 quality summaries reproduce. The final clean-kernel run blocks external Python network access and final-holdout file access, and preserves 137 original data/reference/model files. Notebooks 00-09 contain 90 executed code cells.

```powershell
.\.venv\Scripts\python.exe notebooks/_support/verify_notebooks.py --start 09 --offline
```

Original prediction results are separate from this explanatory sensitivity. No definition is automatically preferred because it gives a more attractive temperature difference.

## Crop-layout prediction sensitivity: notebook 10

[10_Crop_Layout_Prediction.ipynb](10_Crop_Layout_Prediction.ipynb) adds 13 executed code cells and two figures. It uses all 1,380 original development rows and the same four spatial folds. Six feature sets compare no layout, original layout and crop-inclusive layout, with and without explicitly controlling crop fraction. All 24 OLS and 600 RF fits were completed in about 209 seconds.

For a short reading, start with section 1 (comparison table), section 5 (OLS loop), section 6 (RF tuning), section 8 (scores), and the recorded-run interpretation. Sections 2, 3 and 7 document feature, split and reproduction checks. The original OLS/RF A/B predictions and RF tuning reproduce exactly within the declared numeric tolerance.

The new layout helps OLS against no layout, but original layout is better. RF's small initial MAE gain becomes essentially zero after crop fraction is controlled. Fold results and RMSE qualify that conclusion; all are retained. These are predictive sensitivity findings, not causal cooling effects or an independent final test.

The fresh-kernel run blocked external Python network access and final-holdout file access, preserving 137 original files. A subsequent documentation-only update added the recorded interpretation and reran the report writer with no additional fits. Notebooks 00-10 now contain 103 executed code cells. See `reports/notebooks/execution_verification_10.json` and the stage's `documentation_verification.json`.

```powershell
.\.venv\Scripts\python.exe notebooks/_support/verify_notebooks.py --start 10 --offline
```

The feature lists, definitions, seed, candidate grid and comparison plan are saved before fitting. If those change, create a separate experiment output folder rather than overwrite this protocol.

## Fixed-duration neural network: notebook 11

[11_Simple_Neural_Network.ipynb](11_Simple_Neural_Network.ipynb) retains the original A/B columns and vegetation definition. It adds 11 code cells: one small ReLU hidden layer, a visible epoch loop, training-only X/y scaling, eight candidate settings, nested spatial tuning and comparison with verified saved OLS/RF outputs. The per-run budget is 200 networks and 60,000 epoch updates. No GPU or new machine-learning framework is required.

For a short reading, use section 1 (network and parameter counts), section 3 (one-network training loop), section 7 (comparison), section 9 (real curves), and the recorded-run interpretation. The curves use inner spatial validation; final outer scores evaluate models. There is no random early-stopping split or outer-score-based epoch selection.

NN MAE changes from 1.8815 C without layout to 1.8252 C with layout. Only two of four outer regions improve. OLS B and RF B remain better than NN B on average. Some curves show overfitting or difficult spatial transfer. One small search and one seed do not establish the best possible NN or a causal layout effect.

```powershell
.\.venv\Scripts\python.exe notebooks/_support/verify_notebooks.py --start 11 --offline
```

This experiment remains notebook-based; final single-file integration is deferred. Full execution verification is recorded in `reports/notebooks/execution_verification_11.json`, and the stage's final review records preservation and repeated-run agreement.

Final verification: all 11 NN code cells passed from a fresh kernel in 204.29 seconds. All initial training artifacts reproduced byte-for-byte, and 137 original files plus the earlier crop-sensitivity outputs were unchanged. At completion of notebook 11, the sequence had 12 notebooks and 114 executed code cells. The first 200-network run and identical 200-network verification repeat total 400 fitted networks; this does not expand the eight-candidate experiment.

## Spatial early stopping: notebook 12

[12_Neural_Network_Early_Stopping.ipynb](12_Neural_Network_Early_Stopping.ipynb) adds 11 executed code cells. It keeps original vegetation, A/B columns, selected NN settings and the same spatial splits. A simple patience counter monitors the mean of three inner spatial MAEs. The accepted best epoch is used to refit on the full outer training subset; the later stopping epoch is recorded separately. There is no new architecture, alpha, learning-rate, patience or seed search.

Read section 2 (counter and small examples), section 4 (the three inner networks), section 7 (outer comparison), section 9 (overfitting diagnostics) and the recorded interpretation. Both A and B improve on average, but only two regions improve in each, and most of the gain comes from region 3. After stopping, layout B no longer improves average NN prediction. A shorter duration can also miss later inner improvement.

All 32 fits and 2,060 epoch updates ran from a fresh kernel in 15.64 seconds. Scalers, stopping decisions, original training prefixes, saved weights and outer predictions pass checks. External Python network and final-holdout file access were blocked, and 137 original files were unchanged. The later Markdown/report update adds no fits. At completion of notebook 12, the sequence had 13 notebooks and 125 executed code cells.

```powershell
.\.venv\Scripts\python.exe notebooks/_support/verify_notebooks.py --start 12 --offline
```

Original NN and crop-sensitivity outputs remain available. The plotted faint curve tails come from the prior saved 300-epoch run, read only after stopping and verified to share the same observed prefix. They were not used to choose a future checkpoint.

## Current continuation: notebook 13

[13_Longer_Patience.ipynb](13_Longer_Patience.ipynb) adds 12 executed code cells. It changes patience from 20 to 50 and keeps every other modeling/stopping setting fixed. The counter and training-state functions remain visible. A small example shows how extra waiting can reach a later improvement.

Read section 2 for that example, section 7 for selected versus stopping epochs, section 8 for prediction scores, section 10 for curves, and the recorded interpretation. Six of eight selected models remain unchanged. Only B in regions 1 and 2 changes, giving a small average improvement. A's two previously missed late improvements remain missed; even the epoch-1 selection persists.

All 32 fits and 3,252 updates passed a fresh-kernel run in 19.4 seconds, with external Python network and final-holdout access blocked and 137 original files unchanged. Fixed-300/patience-20 prefixes and unchanged predictions reproduce. Later interpretation/report updates add no fits. The current sequence has 14 notebooks and 137 executed code cells.

```powershell
.\.venv\Scripts\python.exe notebooks/_support/verify_notebooks.py --start 13 --offline
```

Keep patience 20, patience 50 and fixed 300 results together. A modest improvement in one feature set does not select a universal final stopping policy or provide independent final-test evidence.
