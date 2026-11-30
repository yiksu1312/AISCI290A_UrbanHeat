# Reference image review

Prepared 2026-11-22. Notebook: `notebooks/08_Reference_Image_Review.ipynb`.

All four original strict edge-density pairs were inspected in three views: historical NAIP, same-date Sentinel-2 RGB, and the existing Dynamic World labels. No pair was replaced because of its appearance. Eight grids have 16 downloaded reference crops and four comparison figures. Each crop has a 600 x 600 m extent with a white square marking the analyzed 300 x 300 m grid.

## Evidence and limits

- All aerial acquisitions are 2022-04-25, 1,148 days before Dynamic World on 2025-06-16. They show finer historical structure, not exact target-date land cover.
- Sentinel-2 is from 2025-06-16 and underlies the Dynamic World predictions. It is a same-date visual reference, not independent validation.
- All image crops cover their central grids completely. Output coordinates agree, and mapped class fractions reproduce the source labels. This does not eliminate original geolocation error or validate the classifications.
- Pairs 1 and 4 contain urban/open-space mixtures. Broad built labels may omit finer vegetation visible in reference images; date, season, resolution and shadows limit that inference.
- Pairs 2 and 3 show row-like planting and woody cover. In pair 3, the map assigns 60%/55% to crops. Because the current vegetation mask excludes crops, some counted edges concern the classifier's crop/tree/shrub division rather than a physical plants-versus-pavement distinction.

These visual observations support investigating label and definition sensitivity. They do not provide corrected labels, an accuracy rate, or proof of cooling. The matched sample remains small and uncertain; the earlier prediction results are unchanged.

## Student review and next decision

Read the four `pair_XX_reference_comparison.png` figures. `ai_visual_observations.csv` records Codex's initial interpretation for all eight grids. `student_image_review.csv` remains uncompleted until the student adds observations; rerunning the notebook preserves those entries.

A useful next analysis is an explicitly labelled vegetation-definition sensitivity that treats crops separately versus included. It should be evaluated as a new diagnostic, with no selective reporting of favorable outcomes. Recent independent imagery or reference labeling would still be needed for target-date accuracy assessment. Do not substitute historical aerial labels directly into the current model.

## Provenance and reproduction

`data/raw/layout_reference_review/manifest.json` stores source IDs, dates, candidates, export grids and file hashes. NAIP was exported to 1 m for display; Sentinel-2 stays at 10 m. Export resolution is not native positional accuracy. Download URLs and credentials are not stored. The first run downloads; later runs use and verify the cache.

The notebook never loads temperature or final holdout data. Existing raster labels, matched pairs, and models remain unchanged. All observations, code, figures and checks are AI-assisted; the student review is a distinct unfinished task.

Sources: [Sentinel-2 harmonized](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_HARMONIZED), [NAIP catalog](https://developers.google.com/earth-engine/datasets/catalog/USDA_NAIP_DOQQ). A separate query of Planetary Computer NAIP found no 2023-to-June-2025 candidates in the selected area. This does not establish that newer imagery is unavailable everywhere.

NAIP credit: USDA Farm Production and Conservation - Business Center, Geospatial Enterprise Operations. Sentinel-2 credit: European Union/ESA/Copernicus.
