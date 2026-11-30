"""Assign spatial roles using coordinates only, before exploring temperatures.

Input: complete 300 m city-grid locations.
Output: an eastern holdout, a gap, and four north/south development folds.
No temperature or land-cover value participates in these decisions.
"""
from itertools import combinations
import numpy as np
import pandas as pd

def assign_spatial_roles(grids, settings, grid_size=300):
    """Choose an eastern whole-block strip close to the requested holdout fraction."""
    result = grids.copy()
    block_size = settings["block_size_m"]
    result["block_col"] = result.easting_min // block_size
    result["block_row"] = result.northing_min // block_size
    result["block_id"] = ["b_"+str(x)+"_"+str(y) for x,y in zip(result.block_col,result.block_row)]
    candidates = []
    for block_col in sorted(result.block_col.unique()):
        cut = int(block_col * block_size)
        if cut <= settings["previous_pilot_east_m"] + settings["gap_m"]:
            continue
        fraction = float((result.easting_min >= cut).mean())
        if 0 < fraction < .5:
            candidates.append((abs(fraction-settings["holdout_fraction"]),cut))
    if not candidates:
        raise ValueError("No holdout strip can avoid the already-inspected pilot.")
    test_cut = min(candidates)[1]
    result["role"] = "development"
    result.loc[result.easting_min >= test_cut,"role"] = "holdout"
    gap = ((result.easting_min < test_cut) &
           (result.easting_min + grid_size > test_cut-settings["gap_m"]))
    result.loc[gap,"role"] = "holdout_gap"
    dev = result[result.role == "development"]
    # Pick whole-block horizontal boundaries that balance geometry counts.
    row_starts = sorted(dev.block_row.unique())
    best = None
    for cuts in combinations(row_starts[1:],settings["cv_folds"]-1):
        labels = np.searchsorted(cuts,dev.block_row.to_numpy(),side="right")
        counts = np.bincount(labels,minlength=settings["cv_folds"])
        if (counts == 0).any():
            continue
        candidate = (float(np.sum((counts-len(dev)/settings["cv_folds"])**2)),cuts)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("Too few spatial block rows for the requested CV folds.")
    cuts = best[1]
    result["cv_fold"] = -1
    result.loc[dev.index,"cv_fold"] = np.searchsorted(cuts,dev.block_row.to_numpy(),side="right")
    boundaries = [int(row_starts[0]*block_size),*[int(x*block_size) for x in cuts],
                  int((row_starts[-1]+1)*block_size)]
    plan = {"method":"Coordinate-only eastern holdout and north/south development bands",
            "test_cut_easting_m":test_cut,"gap_m":settings["gap_m"],"block_size_m":block_size,
            "cv_band_boundaries_northing_m":boundaries,
            "geometry_counts":{k:int(v) for k,v in result.role.value_counts().items()},
            "temperature_used_for_assignment":False}
    return result, plan

def make_cv_splits(development, plan, grid_size=300):
    """Remove a 300 m training gap around each validation band."""
    boundaries = plan["cv_band_boundaries_northing_m"]
    splits = []
    for fold in range(len(boundaries)-1):
        lower, upper = boundaries[fold:fold+2]
        validation = development.cv_fold == fold
        sufficiently_south = development.northing_min + grid_size <= lower-plan["gap_m"]
        sufficiently_north = development.northing_min >= upper+plan["gap_m"]
        training = ~validation & (sufficiently_south | sufficiently_north)
        gap = ~validation & ~training
        if training.sum() < 30 or validation.sum() < 10:
            raise ValueError("A spatial fold has too few usable rows; review study scope.")
        splits.append({"fold":fold,
                       "train_ids":development.loc[training,"grid_id"].tolist(),
                       "validation_ids":development.loc[validation,"grid_id"].tolist(),
                       "buffer_ids":development.loc[gap,"grid_id"].tolist()})
    return splits
