# Pretraining method record

Preparation completed 2026-11-16 (America/Los_Angeles). Extent, quality rules, and splits were locked in `data/processed/study/geography_lock.json` before expanded-area temperature EDA. Later models appear in Steps 3 and 4; the final holdout remains unevaluated.

## Study target and geography

This study examines spatial variation in **LST at the 2025-06-15 overpass**, not air-temperature forecasting, annual risk, or a causal planting effect.

The [Census TIGERweb ACS 2025 incorporated-places layer](https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/18) was queried for STATE=06, NAME=Irvine city, January 1, 2025 vintage. Query parameters, GeoJSON, and metadata are in `data/raw/study/boundary/`. The boundary defines extent rather than X.

Use EPSG:32611 (UTM 11N, metres), with corners at multiples of 300 m. Retain 1731 full city-contained cells: 155.79 square km, about 91.3% of the 170.63 square km city polygon. Exclude 327 partial boundary cells. Narrow and peripheral areas are underrepresented.

The old rectangular pilot has 380 grids, of which 278 are full city cells. Their corrected temperatures agree exactly at CSV precision. The remaining 102 were omitted by geometry, not temperature.

## Sources and dates

| Source | Selected product | Date and notes |
|---|---|---|
| [USGS Landsat C2 L2](https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature) | LC08_L2SP_041036_20250615_02_T1 | 2025-06-15T18:27:58.491521Z; Planetary Computer mirror |
| [Dynamic World V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1) | 20250616T182919_20250616T184204_T11SMT | About one day later; single-image labels and top-1 probability |
| [SRTM](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003) | USGS/SRTMGL1_003 | February 2000; approximately 1 arc-second native product, 30 m UTM export |

Date mismatch, DEM age, and classification error can affect results. The expanded study retained the pilot scenes selected for temporal proximity and usable coverage; no scene was chosen for stronger temperature correlations.

## Temperature

Use original ST_B10 DN and matching QA_PIXEL/QA_RADSAT, not the previously aligned temperature image.

```python
T_C = DN * 0.00341802 + 149 - 273.15
valid = (DN > 0) & ((QA_PIXEL & 63) == 0) & (QA_RADSAT == 0)
```

Bits 0-5 exclude fill, dilated cloud, cirrus, cloud, shadow, and snow; water remains eligible. The grid mean is `sum(valid temperature * overlap area) / sum(valid overlap area)`. Partial boundary pixels contribute only their intersection. Invalid pixels enter neither numerator nor denominator. Require at least 80% valid area, without clipping/imputing according to temperature magnitude. All 1731 grids pass this coverage rule.

An independent equal-area 15 m bookkeeping check gives maximum difference about 2.13e-14 C. It does not create 15 m thermal measurements. ST_QA and ST_CDIST are saved, but no additional uncertainty or cloud-distance thresholds are imposed; residual cloud-edge errors remain possible.

## Cover and layout

DW codes are 0 water, 1 trees, 2 grass, 3 flooded vegetation, 4 crops, 5 shrub, 6 built, 7 bare, 8 snow/ice, and exported missing value 255. Categorical resampling uses nearest neighbour.

Each grid has 900 10 m pixels. Require complete classification and no snow/ice. Class fractions divide by valid classified count, equal to 900 in model rows; nine fractions sum to one. Only predefined columns enter X. Vegetation is fixed to {1,2,5}, excluding crops and flooded vegetation.

- Patch count uses four-neighbour shared sides, not diagonal corners. Adjacent vegetation subclasses can share one patch.
- Edge density counts each internal horizontal/vertical vegetation versus nonvegetation edge once, divided by 9 ha. Exclude the grid frame and boundaries between vegetation subclasses.
- Largest-patch vegetation fraction divides largest patch pixels by total vegetation pixels. It is not whole-landscape-area LPI.
- All three layout values are explicitly zero for zero vegetation.
- Missing or snow/ice grids have missing layout and are excluded; unknown pixels must not create false gaps.

These are within-grid metrics, not entire patches crossing grid boundaries. Use [SciPy four-neighbour label](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html) and [FRAGSTATS boundary concepts](https://www.fragstats.org/index.php/user-guidelines/overview/backgrounds-borders-and-boundaries), without claiming identical default metrics.

DW documentation discusses top-1 confidence thresholds. This version retains labels and reports confidence without masking. A later confidence sensitivity analysis needs a predefined missing-data policy before final testing; missing pixels must not silently become nonvegetation.

## Terrain and mapped water

Elevation averages 100 valid 30 m exported DEM pixels using nearest-neighbour resampling; it is not exact integration over the native geographic DEM. Require complete coverage. Retain valid negative values and record them separately.

Water fraction uses DW class 0. Distance runs from grid centre to the nearest water pixel footprint, not its centre. A centre inside water has distance zero. Use a 3 km context buffer and cap at 3000 m; no current development row reaches the cap. This acknowledges finite coverage, while classification errors or missing water can remain. The variable means distance to mapped water, not guaranteed distance to every real water body. JRC data were not downloaded.

## Sample flow

| Rule | Remaining |
|---|---:|
| Full city cells | 1731 |
| At least 80% valid temperature | 1731 |
| Complete land cover | 1731 |
| No snow/ice | 1728 |
| Complete DEM and finite X | 1728 |

The eligible cells include 1380 development, 308 holdout, and 40 gap cells. Three snow/ice exclusions happened to be in the initially assigned holdout; the split was not redesigned. Quality checking is not holdout prediction evaluation.

## A/B and spatial design

Feature lists are fixed. Exclude IDs, coordinates, folds, QA, and target-derived columns, especially the weighted temperature numerator.

Before expanded temperature EDA, create 1200 m coordinate blocks and choose an eastern whole-block strip near the desired 20% while avoiding the previously inspected pilot. The cut is easting 432000 m: initially 311/1731 (about 18%), later 308 after filtering. Retain at least a 300 m gap. This tests transfer to this eastern area, not every geographic direction.

Four south-to-north development bands use block-edge boundaries with approximately balanced geometric counts.

| Fold | Train | Validation | Buffer |
|---|---:|---:|---:|
| 0 | 951 | 391 | 38 |
| 1 | 1006 | 298 | 76 |
| 2 | 1008 | 301 | 71 |
| 3 | 950 | 390 | 40 |

Every development grid validates once. Exclude training cells within 300 m of the validation band. Lists are disjoint, share no train/validation block, and exclude holdout. Dependence can extend beyond 300 m.

Fit scaling, imputation if needed, feature selection, and models within training only. NN early stopping needs a spatial subset inside the outer training set. A/B tune separately with equal candidate spaces and budgets. Compare MAE(B)-MAE(A) and report RMSE. Freeze decisions before final holdout evaluation.

## Traced anomalies and limits

1. Low confidence: 35.86% of development pixels have top-1 probability below 0.6. The lowest mean-confidence grid, `utm11n_422700_3725400_300`, averages about 0.281. Its 900 labels/probabilities and figures are saved under `reports/pretraining/examples/low_confidence*`. Probabilities are not area fractions or necessarily calibrated accuracy; labels were not changed using y.
2. Negative DEM: eight development grids contain 21 negative pixels, minimum -2 m. Omitting them diagnostically changes a mean by at most about 0.561 m; original features retain them. See `negative_dem_pixel_trace.csv`. A pilot -30 m pixel was also checked against EE. This confirms source provenance, not ground truth.
3. Zero mapped vegetation: 751/1380 grids have no tree/grass/shrub labels. Some all-built pilot grids show green areas in Sentinel RGB. RGB and DW share the observation and are not independent ground truth.
4. Development LST spans about 30.99-51.49 C. High values were not removed merely for exceeding common air temperatures. Final-holdout temperature distributions were not explored.

EDA described observations and limits without revising features, thresholds, or splits. Single-date weather, boundary representation, class error, irrigation, materials, and building height constrain interpretation.

## Checks and remaining work

Preparation included area conservation, independent checks for all city targets, 23 data tests, source/hash checks, and offline rebuilding from another directory with five key artifacts unchanged. Models were fitted later. NN, a fresh environment installation check, and final holdout evaluation remain unfinished. Seven grading categories come from Project 1 feedback, not a separately obtained Project 2 rubric.
