# Vegetation layout: matched-grid exploration

Temperature difference = high-metric grid minus low-metric grid (C). Negative means the high-metric grid is cooler.

This compares observed grids on one date. It does not isolate a single layout variable or estimate causal cooling.

## All comparisons

| Rules | Layout metric | Subset | Pairs | Mean difference C | Median difference C | Higher metric cooler |
|---|---|---|---:|---:|---:|---:|
| strict | Largest patch / all vegetation | all_selected | 6 | +0.040 | -0.250 | 4 / 6 |
| strict | Largest patch / all vegetation | both_vegetation_at_least_10pct | 1 | +1.476 | +1.476 | 0 / 1 |
| strict | Vegetation patch count | all_selected | 2 | +1.029 | +1.029 | 0 / 2 |
| strict | Vegetation patch count | both_vegetation_at_least_10pct | 1 | +1.250 | +1.250 | 0 / 1 |
| strict | Internal edge density (m/ha) | all_selected | 4 | -2.396 | -2.515 | 4 / 4 |
| strict | Internal edge density (m/ha) | both_vegetation_at_least_10pct | 4 | -2.396 | -2.515 | 4 / 4 |
| relaxed | Largest patch / all vegetation | all_selected | 27 | +0.051 | -0.150 | 14 / 27 |
| relaxed | Largest patch / all vegetation | both_vegetation_at_least_10pct | 10 | +0.264 | +0.208 | 4 / 10 |
| relaxed | Vegetation patch count | all_selected | 9 | +0.657 | +1.250 | 3 / 9 |
| relaxed | Vegetation patch count | both_vegetation_at_least_10pct | 4 | +0.047 | +0.478 | 2 / 4 |
| relaxed | Internal edge density (m/ha) | all_selected | 19 | -0.342 | -0.769 | 13 / 19 |
| relaxed | Internal edge density (m/ha) | both_vegetation_at_least_10pct | 18 | -0.197 | -0.655 | 12 / 18 |

## What the comparison covers

- Input: 629 development grids with mapped trees, grass or shrub. All 751 zero-vegetation grids remain in the original prediction dataset.
- Strict: each land-cover fraction and total vegetation differ by at most 5 percentage points, elevation by 20 m, and mapped-water distance by 300 m.
- Both grids must be in the same existing spatial region and within 2 km. Vegetation cover cannot differ by more than a factor of 1.5.
- Relaxed: double the numeric calipers and geographic radius. This is less comparable, not extra independent evidence.
- Require layout gaps of 25 percentage points in largest share, 3 patches, or 50 m/ha in edge density, respectively.
- Match each metric separately. Sort by mean normalized control gap plus normalized geographic distance, then greedily choose pairs without replacement.
- A grid can appear in different metric/profile comparisons. Within one comparison it appears only once.
- The 10% vegetation sensitivity keeps only existing pairs whose two grids both reach 10%. It does not rematch.
- Rules are practical choices fixed after inspecting predictor-only match availability, before calculating these paired temperature differences. Earlier development analyses had already viewed temperatures, so this is exploratory, not preregistered.
- Examples are the first three strict largest-share pairs by matching score, chosen before attaching temperatures.

## Limits

Small matched samples, incomplete control balance, correlated layout metrics, uncertain land-cover labels and unmeasured conditions limit interpretation. Nearby pairs may remain spatially dependent. No p-values or confidence intervals are reported. All four spatial-region summaries, including empty regions, are in by_spatial_region.csv.

The original prediction models and final holdout are not part of this comparison.

## Files

Read summary.csv and paired_temperature_differences.png first. pairs_before_temperature.csv documents selection; pair_results.csv attaches the observed temperatures. pair_covariates.csv reports every matching gap. matching_flow.csv includes unmatched counts. examples/ contains the chosen maps and raw label pixels.

## Method reference

Designing matches before outcome comparison and checking observed covariate balance follow general observational-study principles. This project's simple greedy comparison is not a causal-inference implementation: https://pmc.ncbi.nlm.nih.gov/articles/PMC2943670/

AI disclosure: Codex drafted and ran this analysis, figures and checks. The student is reviewing its logic and examples.
