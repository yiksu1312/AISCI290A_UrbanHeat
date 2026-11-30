# Running the finalized 290A workflow

## What is reproduced

`urban_heat.py` starts with the existing local source rasters and city boundary. It rebuilds all 1,731 full city grids, calculates overlap-area-weighted temperatures and predictors, applies the original quality rules, reconstructs the fixed split IDs, trains seven models with frozen settings, and evaluates the same 308 holdout cells. It saves tables, models and five figures.

This is the finalized main pipeline, not a replay of every exploratory experiment. The historical notebooks retain parameter search, nested spatial validation, crop sensitivity, matched comparisons and early-stopping experiments. The final script deliberately uses the already selected settings. It does not choose another model or duration using the evaluated holdout.

## Existing environment

Open PowerShell in your project folder (the folder containing `urban_heat.py`):

```powershell
.\.venv\Scripts\python.exe urban_heat.py --output reports/my_final_run --verify-reference
```

The script can also be launched from another directory by giving its full path. Input paths are resolved relative to the script. A relative `--output` path is resolved relative to the terminal's working directory.

## New environment

The checked configuration uses Python 3.12.15 on Windows. Clone the repository, which includes the cached inputs and saved reference records:

```powershell
git clone https://github.com/yiksu1312/AISCI290A_UrbanHeat.git
cd AISCI290A_UrbanHeat
python --version
python -m venv .venv-final
.\.venv-final\Scripts\python.exe -m pip install -r requirements-final.txt -c requirements-lock.txt
.\.venv-final\Scripts\python.exe -m pip check
.\.venv-final\Scripts\python.exe urban_heat.py --output reports/fresh_run --verify-reference
```

The package-install step needs internet access. The analysis itself uses only local files. The original requirements and environment remain unchanged. The smaller `requirements-final.txt` is sufficient for this script; installing the original `requirements.txt` is necessary for notebook kernels and the legacy download tools.

`python urban_heat.py` defaults to `reports/final_workflow/`. If that folder already contains results, select a new `--output` directory. No result folder is deleted or silently overwritten.

## Inputs and data access

Required for the main run:

```text
urban_heat.py
configs/final_model_choices.json
data/raw/study/boundary/irvine_2025.geojson
data/raw/study/landsat/manifest.json and the files listed in it
data/raw/study/dynamic_world/manifest.json and the files listed in it
data/raw/study/srtm/manifest.json and the files listed in it
```

The input check verifies all rasters listed in each manifest, including stored Landsat diagnostic bands. Calculations use `ST_B10`, `QA_PIXEL`, `QA_RADSAT`, Dynamic World labels/validity/confidence, and SRTM elevation. The Dynamic World export includes a 3 km surrounding area for water distances.

`--verify-reference` also requires the original development/holdout CSVs and `cv_splits.json` under `data/processed/study/`, plus the prediction CSVs under `reports/notebooks/15_final_training/` and `reports/notebooks/16_final_holdout/`. This flag compares all reconstructed table columns, grid order, fold IDs and the predictions for every model. Feature tolerance is 1e-10; prediction tolerance is 1e-8 C. It does not load the original models for fitting or copy their predictions.

### Data access and sources

The repository includes cached data under `data/raw/study/`; no Earth Engine account is needed for the offline analysis. GitHub access is needed to clone this repository. If transferring the project, copy these files and their manifests together. The largest current individual data file is about 17.17 MB. Do not expect source downloads or authentication to happen inside the final analysis script.

- Landsat: [Microsoft Planetary Computer Landsat Collection 2 Level-2](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2), scene `LC08_L2SP_041036_20250615_02_T1`. Original band URLs are in the local Landsat manifest. [Band scale and quality definitions](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2).
- Dynamic World: [official catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1), image `GOOGLE/DYNAMICWORLD/V1/20250616T182919_20250616T184204_T11SMT`.
- SRTM: [official catalog](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003), `USGS/SRTMGL1_003`.
- Boundary: [Census TIGERweb layer](https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/18); the exact query and downloaded boundary are recorded locally. Live services can change, so the cached boundary is the reproducibility input.

The legacy acquisition code in `run.py` and `src/` is retained for reference. Reacquisition requires the original source settings and, for Earth Engine, a registered project and authorization. A fresh download is not part of the offline reproduction check.

## Read the Python file in order

| Section | What it does | Key idea to explain |
|---|---|---|
| 1 | Defines imports, paths, target and A/B predictors | X contains predictors; y is surface temperature |
| 2 | Checks input files and rebuilds city cells | Geometry defines the split, not temperature |
| 3 | Reads native Landsat pixels and overlap areas | Sum temperature times valid overlap area, divided by valid area |
| 4 | Computes cover fractions, patches, edges, elevation and water distance | Convert spatial pixels into one row per cell |
| 5 | Applies quality rules and recreates split IDs | Same valid rows for A and B; no overlap between train and test |
| 6 | Fits the seven fixed models | Training learns model values; scalers use development rows only |
| 7 | Predicts and calculates MAE/RMSE and B-minus-A changes | Lower error is better; compare each family on identical cells |
| 8 | Saves plots | Shared scales make model maps comparable |
| 9 | Optionally compares the new run with prior results | Check that integration preserved numerical results |
| 10 | Calls the steps in order | The whole run begins here |

Sections 2–4 include the more specialized geospatial work. You do not need to memorize library internals; be able to explain inputs, outputs and why each step is used. Ordinary data-frame operations, loops, scaling, fit/predict and error calculations connect to the course workflow. The [AI-use disclosure](AI_USE_DISCLOSURE.md) records assistance rather than implying independent authorship.

## Outputs

| File inside the selected output directory | Meaning |
|---|---|
| `all_grids.csv`, `sample_flow.csv` | All city cells and quality-filter counts |
| `development.csv`, `holdout.csv`, `cv_splits.json` | Rebuilt eligible tables and development fold IDs |
| `model_choices_used.json`, `models/*.joblib` | Settings and seven newly fitted model bundles |
| `training_metrics.csv`, `development_predictions.csv` | Training fit only; not test performance |
| `nn_training_history.csv` | Development fitting errors for the fixed 25/78 epochs |
| `holdout_metrics.csv`, `holdout_predictions.csv` | Final-test scores and per-grid predictions |
| `layout_comparison.csv`, `grid_layout_error_changes.csv` | A/B differences within each model family |
| `figures/study_and_holdout.png` | Spatial folds, permanent gap, holdout extent and observed temperature |
| `figures/development_overview.png` | Development-only descriptive plots |
| `figures/holdout_model_comparison.png` | All seven MAE/RMSE values |
| `figures/holdout_residual_maps.png` | Predicted minus observed; blue means underprediction |
| `figures/holdout_layout_change_maps.png` | Absolute error B minus A; blue means layout improves prediction |
| `run_checks.json` | Counts, selected epochs, reload checks, optional reference comparison and runtime |

## Research notebooks and historical records

All original notebooks remain. Repeated Markdown coaching/AI paragraphs were cleaned up without changing code cells or saved outputs. The before/after text audit is included in `reports/final_integration_audit/`. Original pre-cleanup notebook copies are retained only in the local archive. Scientific limitations and the dedicated AI disclosure remain.

Historical manifests describe the files at the time of each experiment. Their whole-notebook hashes predate this authorized Markdown cleanup and are retained as historical records, not silently rewritten. In particular, the original notebook-15 historical-file check assumes that earlier notebook files have their original text. For a new full run, use `urban_heat.py`, which is independent of those historical notebook-file hashes and writes to a new directory. Do not rerun exploratory searches to change final choices after examining holdout results.

The integration verification report is `reports/final_integration_audit/verification.json`. It records the actual clean-environment run, numerical comparison and checks that the original data, model files and experiment outputs were preserved.

## Verification completed on November 30, 2026

Both the existing environment and a newly installed isolated environment completed the full workflow. The clean run blocked network access and started with cached source rasters. Its pipeline runtime was 10.27 seconds on this computer, excluding package installation and interpreter startup.

Rebuilt development and holdout model features matched the original tables exactly. Predictions for all seven models matched the original notebook results to within 7.1e-15 C (floating-point roundoff). Independent metric recalculation passed, and both runs produced identical main data, split and score files. All seven original model files and the original experiment outputs remained unchanged. All 17 notebooks passed format validation; their 171 code cells and saved outputs were preserved.

This verifies computational reproduction of the fixed experiment. It does not validate source classifications or supply an additional independent test.


## Repository contents

The repository includes the final script, research notebooks, their supporting `src/` modules and `run.py`, cached data, environment requirements, selected documentation, and scientific reference records. This supports the final `--verify-reference` command without relying on untracked local files. Slides, presentation exports, credentials, virtual environments, temporary logs and duplicate generated runs remain local.
