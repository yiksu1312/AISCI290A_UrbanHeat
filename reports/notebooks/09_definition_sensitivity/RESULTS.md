# Vegetation-definition sensitivity

Same 629 originally vegetated development grids; exploratory matched comparisons.

Original = trees, grass, shrub. With crops = those classes plus crops. Flooded vegetation stays excluded.
Crop-only development grids outside this fixed cohort: 81. No cohort expansion was used.

## Rematched comparisons: all selected pairs

| Definition | Profile | Metric | Pairs | Regions | Mean high-minus-low C | Median C |
|---|---|---|---:|---:|---:|---:|
| original | strict | Largest-patch fraction | 6 | 4 | +0.040 | -0.250 |
| original | strict | Patch count | 2 | 1 | +1.029 | +1.029 |
| original | strict | Edge density | 4 | 2 | -2.396 | -2.515 |
| original | relaxed | Largest-patch fraction | 27 | 4 | +0.051 | -0.150 |
| original | relaxed | Patch count | 9 | 3 | +0.657 | +1.250 |
| original | relaxed | Edge density | 19 | 4 | -0.342 | -0.769 |
| with_crops | strict | Largest-patch fraction | 7 | 4 | +0.462 | +0.551 |
| with_crops | strict | Patch count | 2 | 2 | +0.092 | +0.092 |
| with_crops | strict | Edge density | 3 | 2 | -2.255 | -1.476 |
| with_crops | relaxed | Largest-patch fraction | 22 | 4 | -0.026 | +0.112 |
| with_crops | relaxed | Patch count | 4 | 3 | +2.304 | +1.558 |
| with_crops | relaxed | Edge density | 17 | 4 | -0.491 | -0.734 |

## Fixed original pair eligibility

| Profile | Metric | Original pairs | Still eligible with crops |
|---|---|---:|---:|
| relaxed | Largest-patch fraction | 27 | 14 |
| relaxed | Edge density | 19 | 7 |
| relaxed | Patch count | 9 | 0 |
| strict | Largest-patch fraction | 6 | 4 |
| strict | Edge density | 4 | 2 |
| strict | Patch count | 2 | 0 |

## Scope

All 96 quality/coverage combinations and all four-region summaries are saved, including empty groups. The 10% sensitivity always uses original vegetation cover.
Different rematched means can reflect changed total-cover comparability, contrast eligibility, ordering, and selected pairs. Temperatures and source labels are unchanged.
Existing top-1 confidence concerns nine classes; this analysis does not estimate confidence in a merged vegetation class or establish correct labels.
Definitions are not independent experiments. No p-values, confidence intervals, causal cooling effect, model refit, or final holdout score is reported.

## Interpretation of this recorded run

The definition changes the computed layout, without changing the source pixels or temperatures. Of the 629 grids, 374 contain crop pixels; edge density changes in 359 grids.
Two of the original four strict edge-density pairs lose the required 50 m/ha contrast. Pair 3 changes from a +63.333 to a -1.111 m/ha gap in the original orientation, so it no longer represents a meaningful edge contrast under the alternative definition.
With crops, strict largest-patch matching gives seven pairs and +0.462 C, while relaxed matching gives 22 pairs and -0.026 C. This does not establish a consistent larger-patch-share cooling association.
With crops, strict edge-density matching gives three pairs and -2.255 C, while relaxed gives 17 pairs and -0.491 C. At the 50% whole-grid low-confidence limit, strict retains zero pairs and relaxed retains only one (-0.232 C). Quality and support remain limiting.
The high original-coverage subset also remains small: with crops, strict largest-patch matching has one pair (+1.476 C), strict patch count has none, and strict edge density has two (-2.922 C).

No definition is selected as scientifically correct because of these temperature signs. The original prediction results remain separate and unchanged.
AI disclosure: Codex designed, drafted, ran and checked this sensitivity analysis. Student interpretation is still being developed.
