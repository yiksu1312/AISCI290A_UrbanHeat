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

## Eight research notebooks

The [project README](../README.md#files-to-use) links to the notebook folder. Follow the 01-08 sequence. Install `requirements.txt` with `-c requirements-lock.txt` for the notebook environment, select the project kernel, and use Restart Kernel then Run All. Running 01-08 reproduces all original experiments. The final script remains the shorter route when only the fixed final workflow is needed.

New notebook outputs are saved under `reports/notebook_runs/01/` through `08/`, which stay local. Required earlier reports keep their historical directory names and exact contents so saved model and input checks remain valid. Some later experiments deliberately compare against those verified saved records.

Notebook 07 writes a new training record and checks its selected settings against the unchanged frozen configuration. Notebook 08 reads that completed rerun if available; otherwise it reads the original saved models. Its output folder states whether the models were reproduced or original. Neither path permits holdout-based tuning.

## Reports, plots and local archives

The tracked files in `reports/` are frozen inputs for comparisons and saved-model verification. Do not rename or edit these records. The notebooks write new outputs to `reports/notebook_runs/01/` through `08/`; the final script writes to the selected `--output` folder.

On this computer, `plots/` collects research figures for convenient browsing. Its numbered folders follow the current notebooks, `final_workflow/` contains the five main-workflow figures, and `reference/` contains earlier plots. `plots/index.csv` records the source and checksum of each copy. This collection is a snapshot, not a required input; new runs still save figures under `reports/`.

Local backups, obsolete notebook-building tools, duplicate runs and maintenance checks are under `archive/2026-12-03_cleanup/`. The original notebook backup is at `archive/2026-12-03_cleanup/reports/notebook_merge_audit/original_notebooks_2026-12-01.zip`. Older verification records describe the files and counts at the time they were created.

If notebook 07 reports that its saved setup differs after a code or environment change, move the previous `reports/notebook_runs/07/training/` to a dated local archive before rerunning. Do not edit the saved checksums to bypass this check. Run notebook 08 after the new training run has completed.

## Verification

On December 3, all eight notebooks (173 code cells) completed from fresh kernels with external network access blocked. A dependency trace identified the saved report files each experiment reads. Those files and the protocol/model manifest inputs were checked byte-for-byte in the smaller publication copy. That copy also passed notebooks 01, 02 and standalone 08, plus the complete final script with `--verify-reference`. The holdout checks blocked model fitting. Fixed model settings, including NN durations A: 25 and B: 78, were preserved.

The November 30 clean-environment check reproduced the fixed workflow from cached rasters. Predicted values matched the original results within floating-point roundoff. The current repository cleanup is checked separately using an isolated copy containing only the files intended for GitHub. Local verification details are stored with the dated cleanup archive.

Reproduction checks confirm the computations. They do not validate land-cover classifications or create an additional independent holdout test. The holdout has already been evaluated; model settings remain fixed.

## Repository contents

The repository includes the final script, eight notebooks, supporting `src/` modules and `run.py`, cached data, configuration, pinned requirements, selected documentation, and the report records needed by those workflows. Slides, plot copies, credentials, environments, backups, logs and duplicate generated runs remain local. The obsolete tools that generated the earlier 17-notebook layout are archived locally and are not needed to run the eight current notebooks.
