# Irvine Urban Heat — AI SCI 290A Project 2

**Short presentation:** [Watch on YouTube](https://youtu.be/lYdcSKkwNeQ)

**Question:** Does vegetation layout improve land surface temperature prediction in unseen Irvine areas, beyond land-cover fractions and environmental controls?

Adding vegetation layout lowered the linear regression model’s mean absolute error from **2.244 °C to 2.089 °C (6.9%)** on 308 held-out grids in eastern Irvine. The study measures prediction accuracy for a single summer observation. Estimating the cooling effect of changing vegetation layout would require a separate study design.

[urban_heat.py](urban_heat.py) runs the final workflow from cached rasters through model fitting, holdout evaluation, and plots. The [eight notebooks](notebooks/) show the exploration, model selection, and results.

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

The repository includes the [cached rasters, boundary, and manifests](data/raw/study/) with exact scene IDs, source URLs, and checksums. See the [data sources](docs/DATA_SOURCES.md) and [data dictionary](docs/DATA_DICTIONARY.md).

- Unit: a complete 300 x 300 m cell inside the city, in EPSG:32611 (UTM zone 11N).
- Target: mean daytime land surface temperature in degrees C, weighted by valid original Landsat pixel overlap area. This is surface temperature, not air temperature.
- Quality rules: at least 80% valid temperature area, complete land-cover and elevation data, no snow/ice labels, finite predictors.
- Counts: 1,731 full cells; 1,380 development cells; 308 eligible holdout cells; 40 permanent gap cells; 3 quality exclusions.
- Evaluation: four development spatial folds with 300 m training gaps. The eastern holdout also has a 300 m gap. The holdout has already been evaluated; reproducing it does not create another independent test.

## Exploratory analysis

[Notebook 02](notebooks/02_Grids_and_Features.ipynb) checks temperature aggregation on example grids, plots the development data, and shows the spatial split. The [data preparation record](docs/PRETRAINING_PROTOCOL.md#traced-anomalies-and-limits) traces two unusual cases: a grid with very low land-cover confidence and negative elevation values in eight grids. Low confidence was recorded as a diagnostic, and valid negative elevations were retained. [Notebook 04](notebooks/04_Layout_Comparison_and_Reliability.ipynb) uses matched grids and reference imagery to check how classification uncertainty affects the layout comparisons.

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

[Notebook 07](notebooks/07_Final_Plan_and_Training.ipynb) evaluates eight Random Forest and eight neural network configurations for each feature set on the same four development folds. A and B use the same candidate settings and are tuned separately. Scaling is fitted on training rows. The network settings were selected at 300 epochs, then a patience of 50 epochs was used to choose the final training durations from validation MAE. The final script uses the [saved settings](configs/final_model_choices.json) to refit all seven models on the 1,380 development grids. These settings were fixed before final holdout evaluation.

## Development cross-validation

The table reports equal-weight means across four spatial validation folds, covering 1,380 development grids in total. This comparison uses nested tuning for Random Forest and the original 300-epoch neural network. The shorter training durations above were selected in a later development experiment.

| Model | Mean MAE (°C) | Mean RMSE (°C) | ΔMAE (B − A, °C) |
|---|---:|---:|---:|
| Mean baseline | 2.485 | 3.105 | — |
| OLS A | 1.909 | 2.404 | — |
| OLS B | 1.805 | 2.298 | −0.104 |
| Random Forest A | 1.750 | 2.251 | — |
| Random Forest B | 1.749 | 2.233 | −0.001 |
| Neural network A | 1.881 | 2.418 | — |
| Neural network B | 1.825 | 2.360 | −0.056 |

OLS improved in all four folds. Random Forest had a near-zero average layout gain. The fixed-duration neural network improved in two of four folds. See the [saved scores](reports/notebooks/11_neural_network/model_comparison.csv), [training and validation learning curves](reports/notebooks/11_neural_network/learning_curves.png), and [final duration selection plot](reports/notebooks/15_final_training/nn_duration_selection.png).

## Final holdout results

The final models share the same 308 eastern Irvine holdout grids. A negative ΔMAE means lower prediction error after adding layout. Differences use the unrounded scores.

| Model | MAE (°C) | RMSE (°C) | ΔMAE (B − A, °C) |
|---|---:|---:|---:|
| Mean baseline | 2.553 | 3.164 | — |
| OLS A | 2.244 | 2.823 | — |
| OLS B | **2.089** | **2.652** | −0.156 |
| Random Forest A | 2.801 | 3.260 | — |
| Random Forest B | 2.722 | 3.190 | −0.079 |
| Neural network A | 2.767 | 3.324 | — |
| Neural network B | 2.597 | 3.107 | −0.170 |

Layout lowered average error in all three model families on this holdout. OLS with layout had the lowest MAE and RMSE. Both Random Forest models and both neural networks had higher MAE than the mean baseline. The best model still underpredicted by **1.92 °C on average**, with larger misses among some of the hotter grids. [Notebook 08](notebooks/08_Holdout_Evaluation.ipynb) contains the error maps and [per-grid predictions](reports/notebooks/16_final_holdout/holdout_predictions.csv) are included.

The results support modest predictive value for vegetation layout in this region on June 15, 2025. Classification uncertainty, spatial dependence, and a single temperature observation limit how far the findings generalize. The matched comparisons had few reliable pairs, which limits conclusions about specific arrangements.

## Extensions and limitations

- [Notebook 04](notebooks/04_Layout_Comparison_and_Reliability.ipynb) tests how matched-layout comparisons change when low-confidence land-cover examples are filtered.
- [Notebook 05](notebooks/05_Vegetation_Definition.ipynb) tests a crop-inclusive vegetation definition. The original tree, grass, and shrub definition gave lower OLS validation MAE.
- [Notebook 06](notebooks/06_Neural_Network_Experiments.ipynb) compares fixed training with early stopping and tests patience values of 20 and 50. The benefit of added patience varied by feature set and region.

A possible extension is to investigate underprediction in hotter areas across additional summer observations.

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

The repository keeps only the saved report files needed to run the notebooks and compare results. Their original paths and contents are preserved, including models and the files checked by their manifests. The report directory numbers describe the earlier experiments; the current notebook sequence is 01-08.

Generated results stay in `reports/notebook_runs/` and `reports/final_workflow/`. The local `plots/` folder collects figure copies: `02/` through `08/` for notebook results, `final_workflow/` for the final script, and `reference/` for earlier figures. `plots/index.csv` records each source. These are a snapshot; reruns save new figures to their usual reports folders.

Backups, temporary verification copies and obsolete notebook-generation tools are stored in `archive/2026-12-03_cleanup/`. Slides, plots copies, archives, environments and new runs remain local and are excluded from Git.

## AI assistance

OpenAI Codex drafted and revised much of the implementation, including geospatial processing, model training, verification, plots, and documentation. It also helped with the presentation and speaker notes. I directed the project scope, worked through examples, and am responsible for explaining the code, model choices, and results. See the [detailed AI-use disclosure](docs/AI_USE_DISCLOSURE.md).
