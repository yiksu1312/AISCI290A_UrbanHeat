"""Apply the requested English-only wording without changing notebook calculations."""
from pathlib import Path
import json
import hashlib
import nbformat
import pprint
import re
ROOT = Path(__file__).resolve().parents[2]
CJK = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
notebooks = {}
code_before = {}
for p in sorted((ROOT / 'notebooks').glob('*.ipynb')):
    nb = nbformat.read(p, as_version=4)
    notebooks[p.name] = nb
    code_before[p.name] = json.dumps([dict(c) for c in nb.cells if c.cell_type == 'code'], sort_keys=True)

def heading(number, title, purpose, stage):
    return f'''# {number} - {title}

{purpose}

**Run:** In VS Code, select this project's `.venv` Python kernel. Work through the cells from top to bottom. For a complete rerun, use Restart Kernel, then Run All.
Each notebook runs independently using the existing local data. New outputs go to `reports/notebooks/{stage}/`.

**Learning labels:** "Course foundations" means concepts already encountered in class. "Project extension" means GIS, spatial methods, or engineering support; it does not imply independent mastery.
Codex assisted with the code, explanations, and execution. See the [AI-use disclosure](../docs/AI_USE_DISCLOSURE.md).'''

translations = {
'00_Project_Overview.ipynb': {
0: heading('00', 'Project overview', 'Research question: Does vegetation layout improve single-date land surface temperature prediction in unseen Irvine areas, beyond land-cover fractions and environmental controls?\n\nUse notebooks for learning and exploration now. Consolidate the final workflow into one `.py` file after the analysis is complete.', '00_overview'),
2: '''## 1. Reading order

| Notebook | Question | Main operations |
|---|---|---|
| [01 Data setup](01_Data_Setup.ipynb) | Where do the data come from? | Paths, tables, raster metadata |
| [02 Grid check](02_Grid_Check_and_Temperature.ipynb) | How are a grid's temperature and layout calculated? | Masks, weighted means, counting, plots |
| [03 City features](03_City_Data_and_Features.ipynb) | How is the city training table prepared? | Loops, joins, quality filters, spatial folds |
| [04 Baselines](04_Baseline_Models.ipynb) | Does layout improve OLS prediction? | X/y, Pipeline, fit/predict, MAE |
| [05 Random Forest](05_Random_Forest.ipynb) | Does it also improve a nonlinear model? | Parameter grid, inner tuning, outer scoring |
| [06 Layout comparison](06_Layout_Comparison.ipynb) | Do similar grids with different layouts have different temperatures? | Filtering, matching, map, grouped summaries |

CSV, GeoTIFF, and YAML remain data or configuration files. `src/` and `run.py` retain the existing implementation and GIS utilities.
These seven notebooks are the main learning sequence; there is no need to read every helper script first.''',
4: '''## 2. What is one row? What do A and B compare?

Each row represents one 300 x 300 m grid, or 9 ha. The target is **land surface temperature** on 2025-06-15, not air temperature. Dynamic World labels are from 2025-06-16.
A uses seven cover and environmental variables. B adds three layout variables for the same rows. IDs and quality columns are not model inputs.

Prediction compares spatial validation errors. Matching explores observed temperature differences; it cannot prove that layout causes cooling. The final 308-grid holdout has not been evaluated.''',
6: '''## 3. Snapshot of existing results

This cell reads previously saved development-validation results. Notebooks 04 and 05 retrain the models and verify them. The primary metric is the equally weighted mean MAE across four folds.''',
8: '''## 4. What you should be able to explain

Explain what one row represents, which columns differ between A and B, how training and validation are separated, and why lower prediction error is not cooling.

"I have checked the grid data and compared models using spatial validation. Layout improved OLS, but added very little to Random Forest. I am exploring matched grids to understand associations. The final holdout has not been evaluated."

Next: [01 - Data setup](01_Data_Setup.ipynb).'''},
'01_Data_Setup.ipynb': {
0: heading('01', 'Data setup', 'Check the downloaded data, dates, coordinates, and resolution. No new login or download is needed by default.', '01_data'),
2: '''## 1. Three raster sources and a supporting city boundary

Landsat `ST_B10` contains raw digital numbers (DN); QA determines which pixels are usable. Dynamic World `label` is categorical and must not be mixed using bilinear interpolation.
SRTM supplies elevation. The city boundary defines the study extent and is not a predictor.''',
4: '''## 2. Inspect local files - course foundations and GIS extension

`Path` handles file paths; `rasterio` reads georeferenced images. The analysis uses EPSG:32611, UTM zone 11N in metres.
Landsat pixel edges can be offset from the analysis grid, which is why overlap-area weighting is needed.
**A 30 m delivered raster grid does not mean independent thermal measurements at 30 m resolution.**''',
6: '''## 3. Check the study extent

The 1,731 full grids include three quality exclusions, 1,380 development grids, 308 final holdout grids, and 40 gap grids.
The following **location inventory** is from before quality filtering: it contains 311 holdout grids, rather than the final 308.
The water raster extends 3 km beyond the study bounds, and water distance is capped at 3 km. This variable measures distance to mapped water.''',
8: '''## 4. Optional download recovery - API and GIS extension

The cached files are complete, so leave the switch False. If data are missing, first check the GEE project ID in `.env` and the local authorization, then set it to True.
The helper handles APIs, cache checks, and coordinate exports; see `src/study_data.py`. This network branch was not executed during notebook verification.''',
10: '''## 5. Check your understanding

How do DN, temperature, and class labels differ? Why retain QA? Why export water beyond the study area?

See [DATA_SOURCES](../docs/DATA_SOURCES.md) for product details. Next: [02 - Grid checks](02_Grid_Check_and_Temperature.ipynb).'''},
'02_Grid_Check_and_Temperature.ipynb': {
0: heading('02', 'Grid checks and area-weighted temperature', 'Recalculate several grid temperatures from original pixels, then check vegetation metrics using a real 30 x 30 label array.', '02_grid_checks'),
2: '''## 1. Read the original pixels - GIS extension

`native_cell` retrieves intersecting GeoTIFF pixels, DN, QA, and coordinates. Below, we independently recalculate their overlap areas.
QA bits 0-5 (fill, dilated cloud, cirrus, cloud, cloud shadow, and snow) must all be zero, DN must be positive, and QA_RADSAT must equal zero.''',
4: r'''## 2. Intersection width x height = overlap area - basic mathematics and arrays

Pixels in this scene are 30 m wide, with 15 m from centre to edge. An edge contribution may be 450 square metres, a corner 225, and an interior pixel 900.

$$\bar T = \frac{\sum_{i\in valid} A_iT_i}{\sum_{i\in valid} A_i}$$

Invalid pixels contribute to neither numerator nor denominator. We do not simply average an 11 x 11 array or interpolate new temperature observations.''',
6: '''## 3. Check examples A, B, and C with a loop - course foundations

Repeat the same formula and compare it with the corrected pilot temperatures. The original 30 m pixel geometry is retained without resampling.''',
8: '''## 4. Cover fraction = class pixel count / 900 - course foundations

Use the real grid `utm11n_421200_3723900_300`, crop the original DW labels, and compare them with the saved pixel record.
Vegetation means trees (1), grass (2), and shrub (5). Crops and flooded vegetation are excluded from this definition.''',
10: '''## 5. Three continuous layout metrics - project extension

Four-neighbour connectivity joins pixels through shared sides only. The largest-patch fraction uses **all vegetation** as its denominator. Edge density counts internal vegetation/nonvegetation boundaries and excludes the grid frame.
These are continuous metrics; the model does not assign every grid a category such as concentrated or dispersed.''',
13: '''## 6. Check your understanding

Why does a corner pixel receive less weight? Why divide 222 by 269 rather than 900? Does diagonal contact connect two patches?

Next: [03 - City features](03_City_Data_and_Features.ipynb).'''},
'03_City_Data_and_Features.ipynb': {
0: heading('03', 'City grids and the feature table', 'Recalculate the 1,380 development grids and verify the saved table and spatial folds. Retain the previously locked final holdout extent.', '03_features'),
2: '''## 1. Generate full 300 m grids inside the city - loops and GIS extension

Loop through coordinates, create rectangles, and retain only those fully inside the city. Projection and the `covers` geometry test are GIS extensions.''',
4: '''## 2. Locations determine roles; temperature does not

Keep the locked design: an eastern final holdout, four development bands running from south to north, and a 300 m training/validation gap.
Verify coordinates and select development rows only. The city map shows locations without reading final holdout temperatures.''',
6: '''## 3. Turn imagery into one row - GIS extension

The full function below reads pixels, calculates area-weighted temperature, cover and layout, elevation, and water distance, then joins by ID.
Raster cropping, connected components, and water geometry reuse checked GIS helpers. Notebook 02 breaks down the temperature and layout formulas.
`with ExitStack()` automatically closes files; it does not change the calculation. Start by reading the loop body.''',
10: '''## 4. Quality filtering - Boolean masks

Require at least 80% valid temperature area, complete DW coverage without snow/ice, complete DEM coverage, and finite predictors.
Low confidence is reported as a diagnostic; valid negative elevations are retained. All 1,380 development grids pass. Three other city grids were excluded for snow/ice labels.''',
12: '''## 5. The same rows and target, with two feature sets - course foundations

Select A/B columns explicitly. Do not include every numeric column, ID, location, or QA value.
Check all previously saved numeric fields, including temperature, environmental, layout, and quality information.''',
14: '''## 6. Generate four explicit ID lists - CV foundations and spatial extension

Validation is one geographic band. Training uses other grids at least 300 m from that band. Buffer grids are used for neither fitting nor scoring in that fold.
This is spatial validation, not a random `train_test_split`; the boundaries are not reselected.''',
17: '''## 7. Check your understanding

Why are there 1,731 city grids but 1,380 development rows? Why not fit StandardScaler on the whole table first? What makes the A/B comparison fair?

Next: [04 - Mean baseline and OLS](04_Baseline_Models.ipynb).'''},
'04_Baseline_Models.ipynb': {
0: heading('04', 'Mean baseline and OLS', 'Read the explicit training, prediction, and scoring steps. Compare A/B using identical spatial folds.', '04_baselines'),
2: '''## 1. Load development data and fixed folds

The loader checks file fingerprints, column names, and spatial ID lists; this is engineering support. Actual model training is shown below.
All three models use the same validation rows. The final holdout table is not used.''',
4: '''## 2. MAE and RMSE - course foundations

MAE averages absolute errors. RMSE takes the square root of the mean squared error. Both use degrees Celsius.
StandardScaler learns only from each fold's training rows, so it belongs inside the Pipeline.''',
6: '''## 3. Four folds x three models - focus on this cell

Select train/validation rows, select columns, call `fit(X_train, y_train)`, call `predict(X_validation)`, and calculate errors.
There are 12 fits. Save an out-of-fold (OOF) prediction for every validation grid.''',
8: '''## 4. Score each fold, then average folds equally

Equal weight per region is the primary metric. Pooling all OOF rows uses a different weighting and should be labelled separately.
OLS A is approximately 1.9095 degrees C; B is 1.8054. The difference is about -0.1040 degrees C.''',
11: '''## 5. Verify the original results and calculate one error by hand

A format change should not change predictions. Check every OOF row, rather than only a rounded average.''',
14: '''## 6. How to explain the result

"Adding layout features reduced OLS validation error in all four spatial folds."
This supports additional predictive information for this OLS experiment. It does not mean that layout lowered temperature by 0.104 degrees C or establish a causal effect.

Next: [05 - Random Forest](05_Random_Forest.ipynb).'''},
'05_Random_Forest.ipynb': {
0: heading('05', 'Random Forest and nested spatial tuning', 'Keep the full nested design: select parameters in inner folds and score in outer folds. Run All performs 200 fits and takes some time.', '05_random_forest'),
2: '''## 1. Compare with equal tuning budgets

A/B share the development table, four outer folds, eight parameter candidates, and random seed. RF does not require StandardScaler.
Functions, parameter grids, and CV connect to course foundations. **Nested spatial folds with a gap** are a project extension.''',
5: '''## 2. Inner folds see only the outer training set

Intersect the other three spatial bands with the current outer training IDs while retaining the original gaps.
`check_nested_splits` verifies IDs, spatial blocks, and at least 300 m separation between grid edges.''',
7: '''## 3. Score each parameter candidate

Average the three inner-fold MAEs equally and select the lowest. Ties use candidate order.
Here, validation means inner validation. Outer validation temperatures do not select parameters.''',
10: '''## 4. Outer loop: select, refit, and score

4 outer folds x 2 feature sets x (8 candidates x 3 inner folds + 1 refit) = 200 fits.
Rerun the full search rather than substituting previously selected parameters. Print progress after each outer model finishes.''',
12: '''## 5. Results and reproducibility checks

A is approximately 1.7504 degrees C and B 1.7492. The difference is about -0.0012, with two folds improving and two worsening.
The final RF has not been refitted on all development rows, and the final holdout has not been evaluated.''',
17: '''## 6. Why might OLS and RF differ?

"OLS is linear, so layout features may add patterns it cannot represent using coverage alone. Random Forest can already capture nonlinear relationships and interactions. Layout added little extra predictive information in this experiment."

This is a plausible explanation, not proof of a mechanism. B is slightly worse on pooled OOF MAE. The accurate conclusion is that **the RF MAE improvement is not consistent in this experiment**.

Next: [06 - Matched layout comparison](06_Layout_Comparison.ipynb).'''},
'06_Layout_Comparison.ipynb': {
0: heading('06', 'Matched layout comparison', 'Start with 629 vegetated development grids. Select pairs using features and location, save their IDs, and only then attach temperature.', '06_layout_comparison'),
2: '''## 1. Read features; do not select pairs using temperature

Development temperatures were explored earlier, so this is exploratory analysis, not a preregistered study.
Matching uses cover, environment, location, and layout contrasts. Reproduce the fixed rules without adjusting thresholds to obtain a preferred temperature difference.''',
4: '''## 2. Define similar conditions and different layouts

Strict rules: each cover fraction differs by at most 5 percentage points, elevation by 20 m, and water distance by 300 m. Pairs must be in the same spatial region and within 2 km.
The larger/smaller vegetation fraction ratio must be at most 1.5. The relaxed profile doubles tolerances and radius, but keeps the ratio limit at 1.5.

Compare separately: largest-patch fraction difference at least 0.25, patch-count difference at least 3, and edge-density difference at least 50 m/ha.
High/low refers only to the selected metric, not a predefined layout category. Other layout metrics can change as well.''',
6: '''## 3. Find all eligible candidates - loops and Boolean masks

Check each unordered pair once. Similarity score = mean normalized control difference + separation / maximum separation. A smaller value means a closer match.
Neither temperature nor layout metrics enter this similarity score.''',
8: '''## 4. Choose the closest pairs with sufficient layout contrast - sets and loops

After choosing a pair, add both IDs to `used`. A grid cannot be reused within one profile/metric comparison.
This simple greedy procedure does not guarantee the maximum number of pairs. Reuse across metrics or profiles is allowed, so comparisons are not independent experiments.''',
11: '''## 5. Check matching quality, then attach temperature

Check each tolerance, absence of repeated IDs, and agreement with the original pair list. Read temperature only after these checks. Pair selection does not change with the direction of the temperature difference.''',
14: '''## 6. Temperature differences: positive is warmer, negative is cooler

Difference = high-metric grid minus low-metric grid. Summarize strict/relaxed profiles, each layout metric, and the fixed sensitivity subset with at least 10% vegetation in both grids.
Filter existing pairs without rematching. Small samples and spatial dependence make independent-sample p-values or confidence intervals inappropriate for this descriptive stage.''',
19: '''## 7. Scope of the result

Largest-patch fraction: 6 strict pairs average +0.040 degrees C; 27 relaxed pairs average +0.051.
**There is no stable evidence here that more concentrated vegetation is cooler.** In five of the six strict pairs, both grids have less than 10% vegetation, limiting representation.
Edge density shows a cooler association, but there are only four strict pairs and the result is sensitive to matching rules and classification quality. In two pairs, both grids have over 98% low-confidence pixels. Low confidence is not a known error rate.''',
21: '''## 8. Next steps and explanation checklist

Discuss observed associations and limited matching support, not causal effects. Inspect more real pixels and classification reliability before deciding whether more dates or better common support are needed.

Explain the sequence: 629 grids, similar conditions, contrasting layouts, save pairs before attaching temperature, then summarize distributions and limitations.
Consolidate the final methods into one `.py` file after completing the research. Continue learning and making changes in these notebooks now.'''}
}

for name, updates in translations.items():
    nb = notebooks[name]
    for i, text in updates.items():
        assert nb.cells[i].cell_type == 'markdown'
        nb.cells[i].source = text
    assert not CJK.search(json.dumps(nb, ensure_ascii=False)), name
    assert code_before[name] == json.dumps([dict(c) for c in nb.cells if c.cell_type == 'code'], sort_keys=True)
    nbformat.validate(nb)
    nbformat.write(nb, ROOT / 'notebooks' / name)

# Keep the existing maintainer builder in English as well. Its snapshots contain
# source cells only, never outputs or credentials. Do not run it over student edits.
snapshots = {name: [(c.cell_type, c.source) for c in nb.cells] for name, nb in notebooks.items()}
builder = '''"""Rebuild the English learning notebooks from source snapshots.
Maintainer tool only: rebuilding replaces saved notebook edits and outputs.
"""
from pathlib import Path
import nbformat
ROOT = Path(__file__).resolve().parents[2]
'''
builder += 'SOURCES = ' + pprint.pformat(snapshots, width=110, sort_dicts=False) + '\n'
builder += '''
if __name__ == "__main__":
    for name, items in SOURCES.items():
        cells = [nbformat.v4.new_markdown_cell(text) if kind == "markdown"
                 else nbformat.v4.new_code_cell(text) for kind, text in items]
        nb = nbformat.v4.new_notebook(cells=cells, metadata={
            "kernelspec": {"display_name":"Python (Project2 .venv)", "language":"python", "name":"python3"},
            "language_info":{"name":"python"},
            "project2":{"format":"notebook-first", "language":"English", "ai_assisted":True}})
        nbformat.validate(nb)
        nbformat.write(nb, ROOT / "notebooks" / name)
        print(name)
'''
(ROOT / 'notebooks/_support/build_notebooks.py').write_text(builder, encoding='utf-8')
record = {'notebooks_translated': list(translations), 'all_code_cells_and_saved_outputs_unchanged': True,
          'chinese_characters_in_notebooks': 0, 'notebook_count': 7}
(ROOT / 'reports/notebooks/english_translation_verification.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
print('Translated 7 notebooks. All code cells and outputs are identical to the executed versions.')
