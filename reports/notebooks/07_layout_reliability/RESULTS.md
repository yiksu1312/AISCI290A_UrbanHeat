# Layout reliability check

Exploratory sensitivity analysis of original matched pairs.

All 629 grids reproduce the saved vegetation, confidence, and layout features from original pixels.

| Profile | Metric | Quality limit | Pairs | Mean high-minus-low temperature (C) |
|---|---|---:|---:|---:|
| strict | Largest-patch fraction | 100% | 6 | +0.040 |
| strict | Largest-patch fraction | 75% | 5 | +0.118 |
| strict | Largest-patch fraction | 50% | 1 | -0.849 |
| strict | Largest-patch fraction | 25% | 0 | No pairs |
| strict | Edge density | 100% | 4 | -2.396 |
| strict | Edge density | 75% | 2 | -2.922 |
| strict | Edge density | 50% | 0 | No pairs |
| strict | Edge density | 25% | 0 | No pairs |
| relaxed | Largest-patch fraction | 100% | 27 | +0.051 |
| relaxed | Largest-patch fraction | 75% | 19 | +0.461 |
| relaxed | Largest-patch fraction | 50% | 10 | -0.044 |
| relaxed | Largest-patch fraction | 25% | 1 | +0.005 |
| relaxed | Edge density | 100% | 19 | -0.342 |
| relaxed | Edge density | 75% | 7 | -0.590 |
| relaxed | Edge density | 50% | 0 | No pairs |
| relaxed | Edge density | 25% | 0 | No pairs |

The full CSV also reports patch count and the existing 10% vegetation sensitivity.

Confidence is not a measured error rate. Filtering changes the sample; it does not correct labels or establish causality.
No new matches, model fits, holdout evaluation, p-values, or confidence intervals were used.

Next: inspect independent imagery for uncertain vegetation labels and assess whether additional dates improve sample support.
AI disclosure: Codex drafted and executed this notebook, diagnostic design, figures, and checks.
