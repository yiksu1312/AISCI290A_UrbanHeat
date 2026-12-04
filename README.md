# Irvine Urban Heat — AI SCI 290A Project 2

**Question:** Does vegetation layout improve land surface temperature prediction in unseen Irvine areas, beyond land-cover fractions and environmental controls?

The final comparison is complete. [urban_heat.py](urban_heat.py) reconstructs the study table from cached rasters, fits the seven models with previously selected settings, evaluates the same holdout, and saves scores and maps. The [8 notebooks](notebooks/) retain the exploration, model selection, and verified results.

## Run the final workflow

Open a terminal in the project folder. With an existing project environment:

```powershell
.\.venv\Scripts\python.exe urban_heat.py --output reports/my_final_run --verify-reference
```

Choose a new output folder each time. The script refuses to overwrite a nonempty folder. No Earth Engine login, new download, or notebook execution is needed when the cached data are present.

For a fresh clone and environment, use Python 3.12.15 (repository access is required):

```powershell
git clone https://github.com/yiksu1312/AISCI290A_UrbanHeat.git
cd AISCI290A_UrbanHeat
python -m venv .venv-final
.\.venv-final\Scripts\python.exe -m pip install -r requirements-final.txt -c requirements-lock.txt
.\.venv-final\Scripts\python.exe urban_heat.py --output reports/fresh_run --verify-reference
```

[Running instructions](docs/RUNNING.md) explain inputs, outputs, the code sections, and verification. The repository includes cached data and saved scientific records required by `--verify-reference`. The analysis runs offline after package installation.

## Data and grid definitions

| Input | Observation / source | Use |
|---|---|---|
| Landsat 8 Collection 2 Level-2 | June 15, 2025; Microsoft Planetary Computer | Surface temperature and quality masks |
| Dynamic World V1 | June 16, 2025; Google Earth Engine | 10 m land-cover labels, vegetation layout, water |
| SRTM | February 2000; Google Earth Engine | 30 m elevation |
| Irvine city boundary | Census TIGERweb ACS 2025 / January 1, 2025 | Study extent |

Exact scene IDs, URLs and checksums are saved in `data/raw/study/`. See [dataset sources](docs/RUNNING.md#data-access-and-sources) and the [data dictionary](docs/DATA_DICTIONARY.md).

- Unit: a complete 300 x 300 m cell inside the city, in EPSG:32611 (UTM zone 11N).
- Target: mean daytime land surface temperature in degrees C, weighted by valid original Landsat pixel overlap area. This is surface temperature, not air temperature.
- Quality rules: at least 80% valid temperature area, complete land-cover and elevation data, no snow/ice labels, finite predictors.
- Counts: 1,731 full cells; 1,380 development cells; 308 eligible holdout cells; 40 permanent gap cells; 3 quality exclusions.
- Evaluation: four development spatial folds with 300 m training gaps. The eastern holdout also has a 300 m gap. The holdout has already been evaluated; reproducing it does not create another independent test.

## Compare A and B

**A: seven controls** — tree fraction, grass fraction, shrub fraction, built fraction, mean elevation, water fraction, and distance to mapped water.

**B: A plus three layout variables** — vegetation patch count, internal vegetation edge density (m/ha), and largest-patch area divided by total vegetation area.

Vegetation includes trees, grass and shrub; crops remain excluded. Patches connect through shared sides. Edges count internal vegetation/nonvegetation boundaries, excluding the grid perimeter. All three layout values are zero when vegetation is absent. Water distance measures grid-center distance to a mapped water pixel footprint, capped at 3,000 m. A and B always use identical rows.

## Final models and training rules

| Models | Fixed settings |
|---|---|
| Mean baseline | Development-target mean |
| OLS A and B | Intercept; X scaled on development data |
| Random Forest A and B | 200 trees; maximum depth 6; minimum leaf size 2; all features considered; bootstrap; seed 42 |
| Neural network A and B | One hidden layer of 16 ReLU units; Adam; alpha 0.01; learning rate 0.001; batch size 64; seed 42; X and y scaled on development data |
| Final NN duration | A: **25 epochs**; B: **78 epochs** |

Notebook 07 reproduces the original development-only selection under the frozen protocol. It first chose network settings at 300 epochs, then applied the agreed patience-50 rule to choose duration. The later stopping epochs (75 and 128) are not the final training durations. The final script refits these choices on all 1,380 development rows, with no parameter search or holdout-based changes. The exact choices are in [configs/final_model_choices.json](configs/final_model_choices.json).

## Final holdout results

All seven models were evaluated on the same 308 grids. Lower error is better.

| Model | MAE (C) | RMSE (C) |
|---|---:|---:|
| Mean | 2.553 | 3.164 |
| OLS A | 2.244 | 2.823 |
| OLS B | **2.089** | **2.652** |
| Random Forest A | 2.801 | 3.260 |
| Random Forest B | 2.722 | 3.190 |
| Neural network A | 2.767 | 3.324 |
| Neural network B | 2.597 | 3.107 |

Adding layout reduces MAE by 0.156 C for OLS, 0.079 C for RF, and 0.170 C for NN in this test region. OLS B performs best. Both RF models and both NN models have higher MAE than the mean baseline. All seven underpredict on average.

These results support some additional predictive information from layout for this date and region. They do not identify a causal cooling effect or establish a universally best physical arrangement. Earlier matched comparisons had few reliable comparable pairs. Classification uncertainty, one observation date, spatial dependence, and differences between development and holdout limit the conclusions. Training errors and tuning scores are not test performance.

## Files to use

| Path | Purpose |
|---|---|
| `urban_heat.py` | Final main workflow; ten numbered sections, usable as VS Code Python cells |
| `configs/final_model_choices.json` | Byte-for-byte copy of the choices selected before holdout evaluation |
| `requirements-final.txt` | Packages needed for the final script |
| `requirements-lock.txt` | Original pinned versions; retained unchanged |
| `data/raw/study/` | Cached source rasters and boundary |
| `reports/final_workflow/` | Default generated output; local only |
| [notebooks/](notebooks/) | Eight organized research notebooks, 01–08 |
| `reports/notebooks/15_final_training/` | Original final choices and seven trained models |
| `reports/notebooks/16_final_holdout/` | Original holdout predictions used for reference checks |
| `plots/` | Local collection of research figures, organized by notebook and source |
| `archive/2026-12-03_cleanup/` | Local backups, previous runs and maintenance records |

The final script does not need `src/` or `run.py`; those files remain for historical notebook and download workflows. Exploratory crop, matching and patience comparisons remain in their notebooks rather than being rerun during the final refit.

AI use is documented in [docs/AI_USE_DISCLOSURE.md](docs/AI_USE_DISCLOSURE.md).

The repository keeps only the saved report files needed to run the notebooks and compare results. Their original paths and contents are preserved, including models and the files checked by their manifests. The report directory numbers describe the earlier experiments; the current notebook sequence is 01-08.

Generated results stay in `reports/notebook_runs/` and `reports/final_workflow/`. The local `plots/` folder collects figure copies: `02/` through `08/` for notebook results, `final_workflow/` for the final script, and `reference/` for earlier figures. `plots/index.csv` records each source. These are a snapshot; reruns save new figures to their usual reports folders.

Backups, temporary verification copies and obsolete notebook-generation tools are stored in `archive/2026-12-03_cleanup/`. Slides, plots copies, archives, environments and new runs remain local and are excluded from Git.
