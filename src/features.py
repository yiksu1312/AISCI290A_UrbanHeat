"""Turn raster pixels into understandable 300 m grid features.

Input: original Landsat bands, aligned Dynamic World labels, and SRTM.
Output: one row per grid, with predictors, target, and separate quality columns.
"""
from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from scipy import ndimage
import shapely
from shapely.geometry import shape

from .study_data import study_paths
from .temperature import native_cell, _check_with_equal_area_pieces

CLASS_NAMES = ["water", "tree", "grass", "flooded_vegetation", "crops",
               "shrub", "built", "bare", "snow_ice"]
FEATURES_A = ["tree_fraction", "grass_fraction", "shrub_fraction", "built_fraction",
              "elevation_mean_m", "water_fraction", "distance_to_water_m"]
LAYOUT_FEATURES = ["vegetation_patch_count", "vegetation_edge_density_m_per_ha",
                   "largest_patch_vegetation_fraction"]
FEATURES_B = FEATURES_A + LAYOUT_FEATURES
TARGET = "lst_mean_c"


def landcover_features(labels, vegetation_classes=(1, 2, 5), pixel_size=10):
    """Fractions use classified pixels; layout requires a completely known grid.

    A patch connects through shared sides (4 neighbours), not diagonal corners.
    Edge density counts internal vegetation/nonvegetation sides only.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.size == 0:
        raise ValueError("Expected a nonempty two-dimensional label array.")
    valid = (labels >= 0) & (labels <= 8)
    count = int(valid.sum())
    result = {name+"_fraction": float((labels == i).sum()/count) if count else np.nan
              for i, name in enumerate(CLASS_NAMES)}
    result["dw_valid_fraction"] = count/labels.size
    result["snow_ice_pixel_count"] = int((labels == 8).sum())
    if not valid.all() or (labels == 8).any():
        # Unknown pixels must not split vegetation into artificial small patches.
        result.update({name: np.nan for name in LAYOUT_FEATURES})
        return result
    vegetation = np.isin(labels, vegetation_classes)
    connected, patch_count = ndimage.label(
        vegetation, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    sizes = np.bincount(connected.ravel())[1:]  # Drop background ID 0.
    vegetation_pixels = int(vegetation.sum())
    edge_sides = (np.count_nonzero(vegetation[:, 1:] != vegetation[:, :-1]) +
                  np.count_nonzero(vegetation[1:, :] != vegetation[:-1, :]))
    grid_area_ha = labels.size * pixel_size**2 / 10000
    result.update({
        "vegetation_patch_count": int(patch_count),
        "vegetation_edge_density_m_per_ha": float(edge_sides * pixel_size/grid_area_ha),
        "largest_patch_vegetation_fraction":
            float(sizes.max()/vegetation_pixels) if vegetation_pixels else 0.0,
    })
    return result


def aligned_cell(dataset, bounds, pixel_size):
    """Read exactly 30x30 DW pixels or 10x10 DEM pixels; reject shifted grids."""
    west, south, east, north = bounds
    t = dataset.transform
    if not (t.a == pixel_size and t.e == -pixel_size and t.b == t.d == 0):
        raise ValueError("Unexpected pixel geometry.")
    offsets = [(west-t.c)/pixel_size, (t.f-north)/pixel_size,
               (east-west)/pixel_size, (north-south)/pixel_size]
    if not all(np.isclose(v, round(v), atol=1e-8, rtol=0) for v in offsets):
        raise ValueError("A grid boundary cuts an aligned predictor pixel.")
    col, row, width, height = [int(round(v)) for v in offsets]
    if min(col, row) < 0 or col+width > dataset.width or row+height > dataset.height:
        raise ValueError("Predictor raster does not cover this grid.")
    return dataset.read(1, window=rasterio.windows.Window(col, row, width, height))


def mapped_water_distances(labels, transform, centers, cap_m):
    """Distance to the nearest mapped water pixel FOOTPRINT, capped at 3 km."""
    water = labels == 0
    if not water.any():
        return np.full(len(centers), float(cap_m))
    polygons = [shape(geometry) for geometry, value in
                shapes(water.astype("uint8"), mask=water, transform=transform) if value == 1]
    water_geometry = shapely.union_all(polygons)
    distances = shapely.distance(shapely.points(centers), water_geometry)
    return np.minimum(distances, cap_m)


def build_grid_table(grids, config):
    """Combine temperature, composition, layout, terrain, water, and QA by grid_id."""
    raw, _, _ = study_paths()
    settings = config["study"]
    size = settings["grid_size_m"]
    rows = []
    with ExitStack() as stack:
        native = [stack.enter_context(rasterio.open(raw/"landsat"/(band+".tif")))
                  for band in ["ST_B10", "QA_PIXEL", "QA_RADSAT"]]
        dw = stack.enter_context(rasterio.open(raw/"dynamic_world/label_10m.tif"))
        mask = stack.enter_context(rasterio.open(raw/"dynamic_world/valid_mask_10m.tif"))
        probability = stack.enter_context(rasterio.open(raw/"dynamic_world/top1_probability_10m.tif"))
        dem = stack.enter_context(rasterio.open(raw/"srtm/elevation_30m.tif"))
        for ds in [dw, mask, probability, dem]:
            if ds.crs != rasterio.crs.CRS.from_string(settings["crs"]):
                raise ValueError("Predictor CRS differs from study grid.")
        for ds in [mask, probability]:
            if ds.transform != dw.transform or ds.shape != dw.shape:
                raise ValueError("Dynamic World labels and quality grids differ.")
        labels = dw.read(1)
        valid_mask = mask.read(1)
        if not np.isin(labels, [*range(9), 255]).all():
            raise ValueError("Unknown Dynamic World class code.")
        if not np.array_equal(labels <= 8, valid_mask == 1):
            raise ValueError("Dynamic World label and validity mask disagree.")
        centers = grids[["center_x", "center_y"]].to_numpy()
        distances = mapped_water_distances(labels, dw.transform, centers,
                                           settings["water_distance_cap_m"])
        for i, grid in enumerate(grids.itertuples()):
            bounds = [grid.easting_min, grid.northing_min,
                      grid.easting_min+size, grid.northing_min+size]
            temperature, _ = native_cell(native, bounds, expected_crs=settings["crs"])
            cover = aligned_cell(dw, bounds, 10)
            cover_features = landcover_features(cover, settings["vegetation_classes"])
            confidence = aligned_cell(probability, bounds, 10)
            known = cover <= 8
            if np.any(known & (~np.isfinite(confidence) | (confidence < 0) | (confidence > 1))):
                raise ValueError("Invalid confidence value on a classified pixel.")
            elevation = aligned_cell(dem, bounds, 30).astype(float)
            elevation_valid = np.isfinite(elevation) & (elevation != dem.nodata)
            heights = elevation[elevation_valid]
            row = {"grid_id": grid.grid_id, **temperature, **cover_features,
                   "dw_mean_top1_probability": float(confidence[known].mean()) if known.any() else np.nan,
                   "dw_low_confidence_fraction": float((confidence[known] < .6).mean()) if known.any() else np.nan,
                   "elevation_mean_m": float(heights.mean()) if heights.size else np.nan,
                   "dem_valid_fraction": float(elevation_valid.mean()),
                   "dem_negative_pixel_count": int((heights < 0).sum()),
                   "distance_to_water_m": float(distances[i]),
                   "water_distance_capped": bool(distances[i] >= settings["water_distance_cap_m"])}
            rows.append(row)
            if (i+1) % 400 == 0:
                print(f"Computed {i+1}/{len(grids)} grids.", flush=True)
        table = grids.merge(pd.DataFrame(rows), on="grid_id", validate="one_to_one")
        # Independent area bookkeeping verifies all targets, without inspecting holdout EDA.
        area_check = _check_with_equal_area_pieces(native, table, size)
    return table, area_check


def apply_quality_rules(table, settings):
    """Use rules fixed before expanded EDA; keep excluded rows and reasons visible."""
    result = table.copy()
    q = settings["quality"]
    checks = {
        "temperature_coverage": (result.lst_valid_area_fraction >= q["minimum_lst_valid_fraction"]) &
                                 np.isfinite(result[TARGET]),
        "complete_landcover": result.dw_valid_fraction == 1,
        "no_snow_ice": result.snow_ice_pixel_count == 0,
        "complete_dem": result.dem_valid_fraction >= q["minimum_dem_valid_fraction"],
        "finite_predictors": np.isfinite(result[FEATURES_B]).all(axis=1),
    }
    # These two rules are necessary for our simple patch definition.
    if not q["require_complete_landcover"] or not q["exclude_snow_ice_cells"]:
        raise ValueError("Changing patch missing-data rules requires a new protocol.")
    if q["probability_threshold"] is not None:
        raise ValueError("This protocol reports confidence, without masking low-confidence pixels.")
    reasons = [[] for _ in range(len(result))]
    keep = np.ones(len(result), dtype=bool)
    flow = [{"step": "complete_city_grids", "remaining": len(result), "removed_at_step": 0}]
    for name, passed in checks.items():
        passed = passed.to_numpy()
        for i in np.flatnonzero(~passed):
            reasons[i].append(name)
        removed = int((keep & ~passed).sum())
        keep &= passed
        flow.append({"step": name, "remaining": int(keep.sum()), "removed_at_step": removed})
    result["quality_pass"] = keep
    result["exclusion_reasons"] = [";".join(items) for items in reasons]
    return result, pd.DataFrame(flow)

