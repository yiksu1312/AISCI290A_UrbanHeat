# Irvine Urban Heat — AI SCI 290A Project 2

**Short presentation:** [Watch on YouTube](https://youtu.be/lYdcSKkwNeQ)

**Question:** Does vegetation layout improve land surface temperature prediction in unseen parts of Irvine beyond land-cover fractions and environmental controls?

On 308 held-out grids in eastern Irvine, adding layout lowered the linear regression model’s mean absolute error from **2.244 °C to 2.089 °C (6.9%)**.

## Run the project

[urban_heat.py](urban_heat.py) reproduces the final analysis from the cached data. Use Python 3.12.15 and a new output folder.

```powershell
git clone https://github.com/yiksu1312/AISCI290A_UrbanHeat.git
cd AISCI290A_UrbanHeat
python -m venv .venv-final
.\.venv-final\Scripts\python.exe -m pip install -r requirements-final.txt -c requirements-lock.txt
.\.venv-final\Scripts\python.exe urban_heat.py --output reports/fresh_run --verify-reference
```

The analysis runs offline after installation. See the [running guide](docs/RUNNING.md) for outputs and the [eight notebooks](notebooks/) for exploration and model selection.

## Data and exploration

| Input | Observation and access | Use |
|---|---|---|
| Landsat 8 Collection 2 Level-2 | June 15, 2025 via Microsoft Planetary Computer | Daytime land surface temperature and quality flags |
| Dynamic World V1 | June 16, 2025 via Google Earth Engine | Land cover, vegetation layout, and mapped water |
| SRTM | February 2000 via Google Earth Engine | Elevation |
| Irvine city boundary | Census TIGERweb, January 2025 | Study extent |

Each 300 × 300 m cell has one temperature target, averaged by valid Landsat pixel overlap area. The [data preparation record](docs/PRETRAINING_PROTOCOL.md#traced-anomalies-and-limits) documents quality rules and traces low land-cover confidence and negative elevations. [Notebook 02](notebooks/02_Grids_and_Features.ipynb) shows example grids and the spatial split. The [source guide](docs/DATA_SOURCES.md) links to the products and identifies the cached files.

## Method

- **A** uses tree, grass, shrub, built-up and water fractions, mean elevation, and distance to mapped water.
- **B** adds vegetation patch count, internal edge density, and the share of vegetation in the largest patch. Vegetation includes trees, grass, and shrubs.
- The mean baseline, ordinary least squares (OLS), Random Forest, and a small neural network use the same split. Four spatial validation folds use the 1,380 development grids with 300 m training gaps. The 308 eastern holdout grids also have a 300 m separation gap.
- [Notebook 07](notebooks/07_Final_Plan_and_Training.ipynb) compares eight settings per feature set for each of Random Forest and the neural network. Preprocessing is fitted on training rows. The final neural networks use 25 epochs for A and 78 for B, selected using validation MAE with patience of 50 epochs. The [final settings](configs/final_model_choices.json) were fixed before holdout evaluation.

## Development cross-validation

These are averages across four development folds. The neural network in this comparison ran for 300 epochs before the later duration selection experiment. Negative ΔMAE means lower error after adding layout.

| Model | Mean MAE (°C) | Mean RMSE (°C) | ΔMAE (B − A, °C) |
|---|---:|---:|---:|
| Mean baseline | 2.485 | 3.105 | — |
| OLS A | 1.909 | 2.404 | — |
| OLS B | 1.805 | 2.298 | −0.104 |
| Random Forest A | 1.750 | 2.251 | — |
| Random Forest B | 1.749 | 2.233 | −0.001 |
| Neural network A | 1.881 | 2.418 | — |
| Neural network B | 1.825 | 2.360 | −0.056 |

OLS improved in all four folds. Layout gave a near-zero average MAE gain for Random Forest and helped the fixed-duration neural network in two folds. See the [saved scores](reports/notebooks/11_neural_network/model_comparison.csv), [training and validation curves](reports/notebooks/11_neural_network/learning_curves.png), and [epoch selection plot](reports/notebooks/15_final_training/nn_duration_selection.png).

## Final holdout results

All seven fits were evaluated on the same 308 grids. Differences use unrounded scores.

| Model | MAE (°C) | RMSE (°C) | ΔMAE (B − A, °C) |
|---|---:|---:|---:|
| Mean baseline | 2.553 | 3.164 | — |
| OLS A | 2.244 | 2.823 | — |
| OLS B | **2.089** | **2.652** | −0.156 |
| Random Forest A | 2.801 | 3.260 | — |
| Random Forest B | 2.722 | 3.190 | −0.079 |
| Neural network A | 2.767 | 3.324 | — |
| Neural network B | 2.597 | 3.107 | −0.170 |

OLS with layout had the lowest MAE and RMSE, with a mean underprediction of **1.92 °C**. Both Random Forest and neural network variants had higher MAE than the mean baseline. [Notebook 08](notebooks/08_Holdout_Evaluation.ipynb) shows the error maps and links the results to individual grids.

## Extensions and limitations

The findings reflect one summer temperature observation in Irvine. Estimating cooling from a change in vegetation layout would require a separate study design. The notebooks examine [matched grids and classification confidence](notebooks/04_Layout_Comparison_and_Reliability.ipynb), [the effect of including crops](notebooks/05_Vegetation_Definition.ipynb), and [early stopping](notebooks/06_Neural_Network_Experiments.ipynb). A possible extension is to investigate underprediction in hotter areas across additional summer observations.

I used AI to help develop and check the workflow, especially for geospatial data processing, debugging, and understanding unfamiliar code.
