# Data dictionary

The development and holdout tables contain 41 columns. Fractions use 0-1: 0.25 means 25%. Missing numeric values are empty in CSV; all predefined X and y values in eligible model rows are finite. Empty `exclusion_reasons` can be read as NaN by pandas; this does not mean the predictors are missing.

Select X using `feature_sets.json`: seven columns for A, ten for B. Both use the same rows and y. CSV row numbers are not grid IDs. See [data_dictionary.csv](data_dictionary.csv).

| Column | Category | Unit | Model use | Meaning |
|---|---|---|---|---|
| grid_id | Identifier | none | Excluded from X | Unique UTM11N lower-left coordinates and grid size; join key only |
| easting_min | Location | m | Excluded from X | UTM easting of the left edge |
| northing_min | Location | m | Excluded from X | UTM northing of the lower edge |
| center_x | Location | m | Excluded from X | UTM easting of the centre |
| center_y | Location | m | Excluded from X | UTM northing of the centre |
| block_col | Grouping | integer | Excluded from X | Column of the 1200 m block |
| block_row | Grouping | integer | Excluded from X | Row of the 1200 m block |
| block_id | Grouping | string | Excluded from X | Spatial block ID; not a predictor |
| role | Grouping | category | Excluded from X | development / holdout / holdout_gap |
| cv_fold | Grouping | integer | Excluded from X | Development fold 0-3; otherwise -1 |
| grid_area_m2 | Audit | m2 | Excluded from X | Sum of native-pixel overlap areas; expected 90000 |
| lst_mean_c | Target | C | y | Valid native Landsat temperature weighted by overlap area |
| lst_valid_area_m2 | Temperature quality | m2 | Excluded from X | Valid overlap area; temperature denominator |
| lst_invalid_area_m2 | Temperature quality | m2 | Excluded from X | 90000 minus valid area |
| lst_valid_area_fraction | Temperature quality | 0-1 | Excluded from X | Valid area / 90000; at least 0.8 |
| lst_weighted_numerator_c_m2 | Temperature audit | C*m2 | Excluded from X | Sum of valid temperature times overlap area; leaks y if used as X |
| native_intersecting_pixels | Temperature audit | count | Excluded from X | Native pixels with positive overlap |
| native_valid_intersecting_pixels | Temperature audit | count | Excluded from X | Intersecting pixels passing DN/QA |
| water_fraction | Cover | 0-1 | A and B | DW class 0 (water) pixels / valid classified pixels; model-table denominator 900 |
| tree_fraction | Cover | 0-1 | A and B | DW class 1 (tree) pixels / valid classified pixels; model-table denominator 900 |
| grass_fraction | Cover | 0-1 | A and B | DW class 2 (grass) pixels / valid classified pixels; model-table denominator 900 |
| flooded_vegetation_fraction | Cover | 0-1 | Excluded from X | DW class 3 (flooded_vegetation) pixels / valid classified pixels; model-table denominator 900 |
| crops_fraction | Cover | 0-1 | Excluded from X | DW class 4 (crops) pixels / valid classified pixels; model-table denominator 900 |
| shrub_fraction | Cover | 0-1 | A and B | DW class 5 (shrub) pixels / valid classified pixels; model-table denominator 900 |
| built_fraction | Cover | 0-1 | A and B | DW class 6 (built) pixels / valid classified pixels; model-table denominator 900 |
| bare_fraction | Cover | 0-1 | Excluded from X | DW class 7 (bare) pixels / valid classified pixels; model-table denominator 900 |
| snow_ice_fraction | Cover | 0-1 | Excluded from X | DW class 8 (snow_ice) pixels / valid classified pixels; model-table denominator 900 |
| dw_valid_fraction | Land-cover quality | 0-1 | Excluded from X | Classified pixels / 900; must equal 1 |
| snow_ice_pixel_count | Land-cover quality | count | Excluded from X | Label-8 pixels; must equal 0 |
| vegetation_patch_count | Layout | count | B only | Four-neighbour tree/grass/shrub patches; zero for no vegetation |
| vegetation_edge_density_m_per_ha | Layout | m/ha | B only | Internal vegetation/nonvegetation edge length / 9 ha; excludes grid frame |
| largest_patch_vegetation_fraction | Layout | 0-1 | B only | Largest patch / total vegetation area; zero for no vegetation |
| dw_mean_top1_probability | Land-cover quality | 0-1 | Excluded from X | Mean highest class probability across 900 pixels; not observed accuracy |
| dw_low_confidence_fraction | Land-cover quality | 0-1 | Excluded from X | Fraction with top-1 probability below 0.6; diagnostic, not a filter |
| elevation_mean_m | Environment | m | A and B | Mean of 100 valid exported 30 m SRTM pixels; negative source values retained |
| dem_valid_fraction | Elevation quality | 0-1 | Excluded from X | Valid exported DEM pixels / 100; must equal 1 |
| dem_negative_pixel_count | Elevation quality | count | Excluded from X | Valid negative-elevation pixel count; negative is not automatically missing |
| distance_to_water_m | Environment | m | A and B | Centre to nearest mapped-water pixel footprint; capped at 3000 |
| water_distance_capped | Water-distance audit | Boolean | Excluded from X | Whether the 3000 m cap is reached |
| quality_pass | Quality | Boolean | Excluded from X | Whether all fixed rules pass |
| exclusion_reasons | Quality | string | Excluded from X | Semicolon-separated failed rules; empty for passing rows |

## Other tables

- `grid_inventory.csv`: full city grids before filtering; locations and roles only.
- `quality_inventory.csv`: quality and roles of 1731 grids without holdout temperatures.
- `excluded_grids.csv`: failed quality or holdout-gap rows; gap rows can be valid but intentionally unused.
- `cv_splits.json`: train, validation, buffer grid-ID strings, not DataFrame row numbers.
- `reports/pretraining/sample_flow.csv`: sequential counts; each removed grid counts at its first failed rule only.
- `reports/pretraining/examples/*_pixels.csv`: pixel coordinates, DW label, vegetation mask, patch ID; background 0.
- `negative_dem_pixel_trace.csv`: negative values and diagnostic means excluding them; diagnostic values do not replace features.

See [PRETRAINING_PROTOCOL.md](PRETRAINING_PROTOCOL.md) for formulas and boundary rules.
