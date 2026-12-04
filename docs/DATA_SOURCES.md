# Data sources

The final study uses one summer temperature observation and land-cover data from the following day. Cached files and manifests are included in `data/raw/study/`; an Earth Engine account is not needed to run the saved analysis.

| Dataset | Observation and access | Purpose |
|---|---|---|
| Landsat 8 Collection 2 Level-2 | June 15, 2025; Microsoft Planetary Computer | Surface temperature and quality masks |
| Dynamic World V1 | June 16, 2025; Google Earth Engine | Land-cover fractions, vegetation layout and water |
| SRTM | February 2000; Google Earth Engine | Elevation |
| Irvine city boundary | Census TIGERweb ACS 2025 / January 1, 2025 | Study extent |

Exact scene identifiers, source URLs and checksums are stored in the data manifests. See [running instructions](RUNNING.md#data-access-and-sources) for access details and [the data dictionary](DATA_DICTIONARY.md) for variables.

## Product references

- [Landsat 8 bands, quality flags and scale factors](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2)
- [Microsoft Planetary Computer Landsat collection](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2)
- [USGS surface temperature](https://www.usgs.gov/landsat-missions/landsat-surface-temperature)
- [Dynamic World V1 class definitions](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1)
- [SRTM elevation](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003)
- [Census TIGERweb boundary service](https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/18)

## Processing used in the study

Temperature in degrees C is `ST_B10 * 0.00341802 + 149 - 273.15`. Invalid DN values, QA_PIXEL bits 0-5 and nonzero QA_RADSAT are excluded. Water pixels are retained. Each 300 x 300 m grid mean uses the overlap area of valid original Landsat pixels. The delivered 30 m pixel spacing is finer than the original thermal information; these are not independent 30 m measurements.

Dynamic World class codes are 0 water, 1 trees, 2 grass, 3 flooded vegetation, 4 crops, 5 shrub/scrub, 6 built, 7 bare and 8 snow/ice. Nodata is 255. Class fractions use valid classified area. Vegetation consists of trees, grass and shrub; the crop-inclusive definition is a sensitivity experiment. The exported context extends 3 km beyond the study area for water-distance calculations. SRTM is a static terrain control.

## Pilot and visual checks

The earlier 380-cell pilot uses cached files directly under `data/raw/` and the corrected `data/processed/pilot_grid_temperature.csv`. The older aligned-raster audit is retained for comparison; it is not the final temperature target.

Sentinel-2 RGB data in `data/raw/reference_sentinel2/` support pilot visual checks. Sentinel-2 and NAIP images in `data/raw/layout_reference_review/` support the layout review. These images are not model predictors or definitive ground truth. Their dates, source identifiers and limitations are recorded in the corresponding manifests and notebook 04.

Credentials remain outside the repository. Download and authentication tools are available through `run.py` when new data are needed; routine reproduction uses the cached inputs.
