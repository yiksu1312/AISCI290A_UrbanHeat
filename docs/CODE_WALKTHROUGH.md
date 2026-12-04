# Code guide: inputs, processing, and outputs

The current sequence is [eight notebooks, 01-08](../README.md#files-to-use). Each follows a question, data loading, calculations and results. Notebook 02 explains grid calculations, 03 shows OLS and Random Forest, 04 covers matching, 06 covers neural networks, and 07-08 cover final training and evaluation.

CSV, GeoTIFF, and JSON/YAML retain their roles. `src/` and `run.py` are supporting implementations and reproduction alternatives. The final [urban_heat.py](../urban_heat.py) runs the complete fixed-setting workflow; the notebooks retain the step-by-step experiments.

## Script reference

| Function | Input | Processing | Output |
|---|---|---|---|
| `run.py/main` | Mode, configuration | Dispatch task | Selected workflow |
| `prepare_training` | Pretraining configuration | Coordinate six preparation stages | Tables, folds, plots, manifest |
| `landcover_features` | 30 x 30 labels | Count classes, components, internal edges | Cover and layout |
| `build_grid_table` | Grid locations, rasters | Compute y, X, quality; join by ID | Grid DataFrame |
| `apply_quality_rules` | Table, fixed rules | Flag pass/fail and reasons | Audited table, flow counts |
| `overlap_weights` | Pixel geometry, bounds | Intersect widths and heights | Pixel overlap areas |
| `weighted_statistics` | Temperature, area, validity | Weight valid pixels only | Mean, denominator, diagnostics |
| `assign_spatial_roles` | Locations, settings | Lock eastern holdout and four bands | Roles, folds, split plan |
| `make_cv_splits` | Development rows, split plan | Select train/validation/buffer IDs | Four ID lists |
| `baselines.py` | Development table, folds | Mean baseline and OLS A/B | Scores, OOF predictions, coefficients |
| `random_forest.py` | Same table and folds | Inner tuning, outer scoring | RF results and tuning audit |
| `layout_matching.py` | Development predictors | Match before attaching temperatures | Pairs and descriptive summaries |

`validate_pretraining()` checks computation, IDs, ranges, feature lists, and spatial separation. It does not train or evaluate a model.

## Six preparation stages

1. Define full 300 m cells and assign roles using locations.
2. Verify cached data identity/content; download only when needed.
3. Turn pixels into rows: weighted temperature, cover, terrain, layout, and mapped-water distance.
4. Apply fixed quality rules and retain failure reasons.
5. Use identical A/B rows and precomputed spatial CV lists.
6. Save CSVs, dictionary, development EDA, and fingerprints.

## Understand the basic calculations

```python
valid = (labels >= 0) & (labels <= 8)
count = int(valid.sum())
tree_fraction = (labels == 1).sum() / count
vegetation = np.isin(labels, [1, 2, 5])
```

Comparisons produce Boolean arrays; summing counts True values. `ndimage.label()` assigns connected vegetation IDs with background 0. It is a connected-component algorithm, not a trained classifier or K-means. `np.bincount()` counts component pixels; remove background before finding the largest patch.

```python
vegetation[:, 1:] != vegetation[:, :-1]
```

This compares neighbouring columns. True indicates a vegetation/nonvegetation boundary. Count horizontal and vertical boundaries, multiply by 10 m, and divide by 9 ha.

## Supporting files

- `study_data.py`: boundary, grid geometry lock, expanded raster acquisition.
- `earth_engine.py`: authorization, aligned DW/DEM exports, pilot RGB.
- `landsat.py`: scene search and original-band window downloads.
- `common.py`: root-relative paths, configuration, hashes, QA, raster writing.
- Report modules: figures, development EDA, anomalies, and hand-check examples.
- `validate.py` and `inspect_grids.py`: historical pilot checks.
- `tests/`: small calculations, missing-data handling, and spatial isolation.

The old `pilot_grid_audit.csv` contains the original aligned-raster approximation. Use `pilot_grid_temperature.csv` for corrected pilot temperature, and the study table for modeling.

## Course connections

Variables, functions, loops, conditions, lists, dictionaries, Boolean masks, means, proportions, and matrix dimensions connect to programming and statistics foundations. X/y and observations/features connect to 220. CV, StandardScaler, and Pipeline connect to earlier preprocessing lessons. Correlation versus causation and anomaly checking connect to Project 1.

CRS, GeoTIFF, QA bits, exact pixel geometry, connected patches, edge conventions, spatial bands, and gaps are project extensions. PCA, KNN and K-means were not added simply because they appeared in recent classes. notebook 06 (fixed-duration experiment) adds the requested small NN and real learning curves, using the reviewed backpropagation and epoch-recording concepts.

## Select features explicitly

```python
import json
import pandas as pd
with open("data/processed/study/feature_sets.json", encoding="utf-8") as file:
    columns = json.load(file)
data = pd.read_csv("data/processed/study/development.csv")
X_A = data[columns["A"]]       # 1380 x 7
X_B = data[columns["B"]]       # 1380 x 10
y = data[columns["target"]]    # The same 1380 targets
```

Do not use all numeric columns as X: the wide table also includes target-derived numerators, areas, locations, and fold information.
Explain what a row represents, how y is calculated, what differs in A/B, and why validation uses separate areas. Consult the [AI-use disclosure](AI_USE_DISCLOSURE.md) when describing authorship.

## Notebook 04: confidence and sample support

The new notebook shows the additional logic directly. `probability < 0.60` is a Boolean pixel mask; `.mean()` gives a fraction. Restricting that mask to vegetation pixels changes the denominator. Taking a pair's maximum low-confidence fraction requires both grids to meet a limit; taking its minimum vegetation fraction requires both to meet the coverage rule. Saved pair IDs are filtered, then temperatures are joined. No rematching takes place.

The original-pixel audit uses the existing `aligned_cell` and `landcover_features` GIS helpers. All 48 diagnostic combinations, including empty subsets, remain in the output. A zero-pair subset has a missing mean. Use this notebook to distinguish correct calculations from uncertain source labels.

## Notebook 04: reference imagery and visual interpretation

The notebook fixes the existing eight grid IDs, obtains two RGB sources for each, verifies the cached files, and plots matching projected extents. `np.moveaxis()` changes a three-band image from bands/rows/columns to rows/columns/colors for Matplotlib. Simple indexing selects the central 300 m square. Display brightness changes affect the figure only.

The source-selection loop, Earth Engine export, raster coordinates and hashes are GIS/reproduction support. The visual interpretation remains separate from computation. Historical NAIP and same-date Sentinel-2 answer different questions; neither supplies verified 2025 labels. Original class fractions show why excluding crops affects the meaning of an edge. Student observations are kept in a separate CSV, which reruns preserve.

## Notebook 05: what changes when crops count as vegetation?

`np.isin(labels, [1, 2, 5])` is the original mask; adding `4` includes crops. The visible `layout_from_mask` function labels four-neighbor patches, counts internal boundary sides, and divides by the correct vegetation/grid area. Bridge and island examples show why adding pixels can either reduce or increase patch count.

The original 629-grid cohort is fixed. First, the original pair IDs and orientation are kept while new contrasts and total-cover limits are checked. Then the existing notebook 04 (matched-grid comparison) matching helpers are reused with definition-specific total cover and layout. Pair lists and quality-subset membership are saved before temperatures are joined. All other cover/environment controls stay unchanged.

A same-pair temperature difference cannot change merely because its layout is renamed. A rematched mean can change because the selected pairs or metric orientation change. The notebook makes those steps separate and verifies original results. Merging land-cover classes does not estimate a new binary-class confidence or establish source-label accuracy.

## Notebook 05: do the new layout columns improve prediction?

Use the complete 1,380-row development table. The 629-row matching cohort answers a different question. Recalculate the three layout metrics with crops included, preserve original columns, and give the new columns the suffix `_with_crops`.

The feature dictionary contains six explicit lists. A has seven controls; B adds original layout; C adds crop-inclusive layout. The corresponding `_crop` lists add crop fraction to those controls. Comparing C with B changes the layout definition. Comparing C with A tests whether the new columns add predictive information. Repeat both comparisons within the crop-control block.

The OLS cell loops over spatial folds and feature lists, builds a Pipeline, calls `fit()` on training rows, and calls `predict()` on validation rows. The RF tuning function repeats the same fit/predict steps for each candidate on three inner folds. It chooses the lowest mean inner MAE, refits that choice on outer training rows, and then evaluates outer validation rows. Outer validation targets never choose RF settings.

The primary score averages four fold MAEs equally. Pooled OOF MAE averages absolute errors across all grids, giving larger folds more weight. A negative candidate-minus-reference difference means lower prediction error, not lower observed temperature or a causal cooling effect.

The predictive sensitivity experiment defines the feature sets, fits OLS and RF, and compares their errors. Feature, split, and reproduction checks support the comparison. The experiment saves 24 OLS fits and 600 RF fits, with all candidates and contrasts reported.

## Notebook 06: a small neural network

The network has one ReLU hidden layer and one linear output. With 16 hidden units, A has 145 parameters and B has 193. Training uses scikit-learn arrays with one example per row. The NumPy forward check transposes inputs and learned weights to put examples in columns, using lists `W`, `b`, `z`, and `h`. Pre-activations are stored in `z`; the next layer receives the activated `h`.

`fit_network()` scales X and y using training rows only, creates the model once, and calls `partial_fit()` once per epoch. That call includes mini-batch updates, backpropagation, and Adam. Batch size 64 means an epoch contains several weight updates. The initial learning rate is `learning_rate_init`; `alpha` is L2 regularization. Neither parameter changes during this notation clarification.

The reported MSE is the mean squared Celsius prediction error measured after each epoch. The optimizer's scaled half-squared-error objective, including regularization, is a different value. Scaling the target and using Adam are explicit implementation choices; a hand-written full-batch gradient descent loop would not reproduce the same training path.

The fixed-duration experiment selects among eight candidates within three inner spatial folds, then evaluates each refitted model on an outer region. All four outer folds and both feature sets are retained. The NumPy check reproduces the saved predictions without training or changing weights.

Forward-pass notation follows the supplied `Week10-Tuesday.ipynb` lecture equations. Gradient-descent loops, mini-batches, and training-loss stopping are covered in the supplied `Week8-Tuesday.ipynb`, `Week8-Thursday.ipynb`, and completed `Week9-Tuesday (1).ipynb` notes. These materials explain related concepts; the project uses library-managed training and a separate spatial-validation stopping rule. AI-assisted implementation is documented in [AI-use disclosure](AI_USE_DISCLOSURE.md).

## Notebook 06: early stopping using spatial validation

`update_stopping()` is a small `if/else`: save an improved MAE and epoch and reset `wait`, otherwise add one to `wait`. `choose_duration()` advances three inner networks by one epoch, averages their MAEs equally and applies that counter. It stops after 20 non-improving epochs or at 300. The selected epoch and stopping epoch answer different questions: which duration was accepted, and when there was enough evidence to stop waiting.

The network settings are taken from the fixed-duration experiment's inner-only selections. This first stopping experiment changes duration only. A new network trains on all outer training rows for the selected duration and then predicts outer validation once. The built-in random early-stopping subset is not used. We do not restore different inner-fold checkpoints into the outer model.

Source scalers, original training prefixes and a replay of the saved patience decisions are checked. The original 300-epoch curves are loaded after training for diagnostics and verification; their future tails cannot choose the new duration. Actual outer errors, rather than the selected inner errors alone, evaluate the result.

Averages improve for both feature sets, but only two regions improve in each. The one-epoch selection and two missed later inner improvements illustrate that patience is a rule, not a guarantee of an optimal epoch. The changed direction of the NN layout gain also shows why training decisions and regional variability belong in the explanation. The fixed final workflow is available in `urban_heat.py`.

## Notebook 06: patience 20 versus 50

The stopping counter, training-state function and three-inner-network epoch loop are reused. Only `PATIENCE` changes to 50. Width, alpha, learning rate, seed, threshold, maximum epoch and spatial IDs remain fixed. The delayed-improvement example shows why extra waiting can help, without assuming that it will help every real region.

The new duration table makes waiting and selecting separate. Six of eight selected epochs stay unchanged, so their predictions must reproduce patience 20. Two B models select later epochs and improve slightly. Both previously missed A recoveries still occur after the longer rule has stopped.

The measured new inner curves and outer-training curves reproduce the corresponding original prefixes. Faint future tails are diagnostic records loaded after decisions. Outer MAE/RMSE, including unchanged and worse comparisons, assess the actual prediction result. This is one exploratory follow-up, not a search for optimal patience or a final-test result.
