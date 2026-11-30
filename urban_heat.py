"""AI SCI 290A Project 2: reproduce the final urban-heat comparison.

Run: python urban_heat.py
Inputs: cached study rasters, city boundary, and frozen model choices.
Outputs: newly computed tables, seven fitted models, scores, and maps.
The earlier notebooks document exploration and parameter selection.
This file refits the selected settings; it does not search or tune on holdout.
"""

# %% 1. Imports, paths, and the research comparison
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a desktop window.
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle, Patch
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window, from_bounds
from scipy import ndimage
import shapely
from shapely.geometry import shape, box
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/study"
CRS = "EPSG:32611"
GRID_SIZE = 300
HOLDOUT_CUT = 432000
GAP = 300
FOLD_BOUNDARIES = [3717600, 3723600, 3726000, 3728400, 3736800]
TARGET = "lst_mean_c"
CLASS_NAMES = ["water", "tree", "grass", "flooded_vegetation", "crops",
               "shrub", "built", "bare", "snow_ice"]
FEATURES_A = ["tree_fraction", "grass_fraction", "shrub_fraction", "built_fraction",
              "elevation_mean_m", "water_fraction", "distance_to_water_m"]
LAYOUT_FEATURES = ["vegetation_patch_count", "vegetation_edge_density_m_per_ha",
                   "largest_patch_vegetation_fraction"]
FEATURES_B = FEATURES_A + LAYOUT_FEATURES
MODEL_ORDER = ["mean", "ols_a", "ols_b", "rf_a", "rf_b", "nn_a", "nn_b"]
MODEL_LABELS = ["Mean", "OLS A", "OLS B", "RF A", "RF B", "NN A", "NN B"]


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# %% 2. Read cached inputs and reconstruct the fixed city grid
def check_inputs():
    """Check original raster fingerprints and the choices frozen before testing."""
    for folder in ["landsat", "dynamic_world", "srtm"]:
        manifest = json.loads((RAW / folder / "manifest.json").read_text(encoding="utf-8"))
        for item in manifest["files"]:
            path = ROOT / item["path"]
            if file_hash(path) != item["sha256"]:
                raise ValueError("Source raster changed: " + str(path))
    boundary = RAW / "boundary/irvine_2025.geojson"
    assert file_hash(boundary) == "f1c9a41f836bfb325246f2a2751904561e277c838e0f75719831b166d81d023b"
    path = ROOT / "configs/final_model_choices.json"
    assert file_hash(path) == "bec631e1f5ea40c9337ab878b7a2ef2d6a91da4a85a5fa65979ced73f65fbdd7"
    choices = json.loads(path.read_text(encoding="utf-8"))["models"]
    assert list(choices) == MODEL_ORDER
    for name, choice in choices.items():
        expected = [] if name == "mean" else FEATURES_A if name.endswith("_a") else FEATURES_B
        assert choice["columns"] == expected
    return choices


def make_grids():
    """Keep full 300 m cells inside Irvine and reuse the frozen spatial boundaries."""
    data = json.loads((RAW / "boundary/irvine_2025.geojson").read_text(encoding="utf-8"))
    transformer = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    city = shapely.transform(shape(data["features"][0]["geometry"]),
                             transformer.transform, interleaved=False)
    assert city.is_valid
    west, south, east, north = city.bounds
    rows = []
    for y in range(math.floor(south / 300) * 300, math.ceil(north / 300) * 300, 300):
        for x in range(math.floor(west / 300) * 300, math.ceil(east / 300) * 300, 300):
            if city.covers(box(x, y, x + 300, y + 300)):
                rows.append({"grid_id": f"utm11n_{x}_{y}_300", "easting_min": x,
                             "northing_min": y, "center_x": x + 150.0, "center_y": y + 150.0})
    grids = pd.DataFrame(rows)
    grids["block_col"] = grids.easting_min // 1200
    grids["block_row"] = grids.northing_min // 1200
    grids["block_id"] = [f"b_{x}_{y}" for x, y in zip(grids.block_col, grids.block_row)]
    grids["role"] = "development"
    grids.loc[grids.easting_min >= HOLDOUT_CUT, "role"] = "holdout"
    gap = (grids.easting_min < HOLDOUT_CUT) & (grids.easting_min + 300 > HOLDOUT_CUT - GAP)
    grids.loc[gap, "role"] = "holdout_gap"
    grids["cv_fold"] = -1
    development = grids.role == "development"
    grids.loc[development, "cv_fold"] = np.searchsorted(
        FOLD_BOUNDARIES[1:-1], grids.loc[development, "northing_min"], side="right")
    assert len(grids) == 1731
    assert grids.role.value_counts().to_dict() == {"development": 1380, "holdout": 311, "holdout_gap": 40}
    return grids


# %% 3. Calculate temperature using original-pixel overlap areas
def landsat_valid(dn, qa_pixel, qa_radsat):
    # Bits 0..5: fill, dilated cloud, cirrus, cloud, shadow, snow.
    return (dn > 0) & ((qa_pixel.astype("uint16") & 63) == 0) & (qa_radsat == 0)


def overlap_weights(transform, shape, bounds):
    """Exact projected overlap area (m2) for each unrotated, north-up pixel."""
    if transform.b != 0 or transform.d != 0 or transform.a <= 0 or transform.e >= 0:
        raise ValueError("Expected an unrotated north-up raster.")
    west, south, east, north = bounds
    if east <= west or north <= south:
        raise ValueError("Grid bounds must have positive area.")
    x = transform.c + np.arange(shape[1]) * transform.a
    top = transform.f + np.arange(shape[0]) * transform.e
    dx = np.maximum(0, np.minimum(x + transform.a, east) - np.maximum(x, west))
    dy = np.maximum(0, np.minimum(top, north) - np.maximum(top + transform.e, south))
    return dy[:, None] * dx[None, :]


def weighted_statistics(temperature, area, quality_valid):
    """Exclude invalid temperatures from both numerator and denominator."""
    temperature, area = np.asarray(temperature, dtype=float), np.asarray(area, dtype=float)
    quality_valid = np.asarray(quality_valid, dtype=bool)
    if temperature.shape != area.shape or area.shape != quality_valid.shape:
        raise ValueError("Temperatures, areas and quality masks must share a shape.")
    if not np.isfinite(area).all() or (area < 0).any() or area.sum() <= 0:
        raise ValueError("Overlap areas must be finite, nonnegative and have a positive sum.")
    included = quality_valid & np.isfinite(temperature) & (area > 0)
    valid_area = float(area[included].sum())
    total_area = float(area.sum())
    numerator = float(np.sum(temperature[included] * area[included], dtype=np.float64))
    return {
        "grid_area_m2": total_area,
        "lst_mean_c": numerator/valid_area if valid_area else float("nan"),
        "lst_valid_area_m2": valid_area,
        "lst_invalid_area_m2": total_area-valid_area,
        "lst_valid_area_fraction": valid_area/total_area,
        "lst_weighted_numerator_c_m2": numerator,
        "native_intersecting_pixels": int((area > 0).sum()),
        "native_valid_intersecting_pixels": int(included.sum()),
    }


def native_cell(datasets, bounds, expected_crs=None):
    """Read the original pixels intersecting one grid and retain their contributions."""
    dn_ds, qa_ds, rad_ds = datasets
    if dn_ds.crs is None or not dn_ds.crs.is_projected or dn_ds.crs.linear_units != "metre":
        raise ValueError("Native temperature area calculation requires a projected CRS in metres.")
    if expected_crs is not None and dn_ds.crs != rasterio.crs.CRS.from_user_input(expected_crs):
        raise ValueError("Native raster and grid CRS differ; coordinate bounds cannot be mixed.")
    for ds in [qa_ds, rad_ds]:
        if ds.transform != dn_ds.transform or ds.crs != dn_ds.crs or ds.shape != dn_ds.shape:
            raise ValueError("Native DN and QA rasters do not share one grid.")
    w = from_bounds(*bounds, transform=dn_ds.transform)
    r0, c0 = math.floor(w.row_off), math.floor(w.col_off)
    r1, c1 = math.ceil(w.row_off+w.height), math.ceil(w.col_off+w.width)
    if c0 < 0 or r0 < 0 or c1 > dn_ds.width or r1 > dn_ds.height:
        raise ValueError("Native crop does not cover the requested grid.")
    window = Window(c0, r0, c1-c0, r1-r0)
    dn, qa, rad = [ds.read(1, window=window) for ds in datasets]
    transform = dn_ds.window_transform(window)
    area = overlap_weights(transform, dn.shape, bounds)
    expected_area = (bounds[2]-bounds[0])*(bounds[3]-bounds[1])
    if not np.isclose(area.sum(), expected_area, atol=1e-6, rtol=0):
        raise ValueError("Pixel overlap areas do not sum to the grid area.")
    valid = landsat_valid(dn, qa, rad)
    temperature = dn.astype("float64")*0.00341802 + 149.0 - 273.15
    stats = weighted_statistics(temperature, area, valid)
    rr, cc = np.indices(dn.shape)
    kept = area > 0
    used_area = np.where(valid, area, 0)
    contribution = np.where(valid, temperature*area, 0)
    weights = used_area/stats["lst_valid_area_m2"] if stats["lst_valid_area_m2"] else np.zeros_like(area)
    detail = pd.DataFrame({
        "native_row": (rr+r0)[kept], "native_col": (cc+c0)[kept],
        "center_x": (transform.c+(cc+.5)*transform.a)[kept],
        "center_y": (transform.f+(rr+.5)*transform.e)[kept],
        "ST_B10_DN": dn[kept], "QA_PIXEL": qa[kept], "QA_RADSAT": rad[kept],
        "quality_valid": valid[kept],
        "temperature_c": np.where(valid,temperature,np.nan)[kept],
        "overlap_area_m2": area[kept], "valid_overlap_area_m2": used_area[kept],
        "normalized_valid_area_weight": weights[kept],
        "weighted_contribution_c_m2": contribution[kept],
    })
    return stats, detail


# %% 4. Calculate land cover, layout, elevation, and water distance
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


def build_grid_table(grids):
    """Combine temperature, composition, layout, terrain, water, and QA by grid_id."""
    raw = RAW
    size = GRID_SIZE
    rows = []
    with ExitStack() as stack:
        native = [stack.enter_context(rasterio.open(raw/"landsat"/(band+".tif")))
                  for band in ["ST_B10", "QA_PIXEL", "QA_RADSAT"]]
        dw = stack.enter_context(rasterio.open(raw/"dynamic_world/label_10m.tif"))
        mask = stack.enter_context(rasterio.open(raw/"dynamic_world/valid_mask_10m.tif"))
        probability = stack.enter_context(rasterio.open(raw/"dynamic_world/top1_probability_10m.tif"))
        dem = stack.enter_context(rasterio.open(raw/"srtm/elevation_30m.tif"))
        for ds in [dw, mask, probability, dem]:
            if ds.crs != rasterio.crs.CRS.from_string(CRS):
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
                                           3000)
        for i, grid in enumerate(grids.itertuples()):
            bounds = [grid.easting_min, grid.northing_min,
                      grid.easting_min+size, grid.northing_min+size]
            temperature, _ = native_cell(native, bounds, expected_crs=CRS)
            cover = aligned_cell(dw, bounds, 10)
            cover_features = landcover_features(cover, (1, 2, 5))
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
                   "water_distance_capped": bool(distances[i] >= 3000)}
            rows.append(row)
            if (i+1) % 400 == 0:
                print(f"Computed {i+1}/{len(grids)} grids.", flush=True)
        table = grids.merge(pd.DataFrame(rows), on="grid_id", validate="one_to_one")
    return table


def apply_quality_rules(table):
    """Use rules fixed before expanded EDA; keep excluded rows and reasons visible."""
    result = table.copy()
    checks = {
        "temperature_coverage": (result.lst_valid_area_fraction >= 0.8) &
                                 np.isfinite(result[TARGET]),
        "complete_landcover": result.dw_valid_fraction == 1,
        "no_snow_ice": result.snow_ice_pixel_count == 0,
        "complete_dem": result.dem_valid_fraction >= 1.0,
        "finite_predictors": np.isfinite(result[FEATURES_B]).all(axis=1),
    }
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


# %% 5. Check the final tables and reproduce the development fold IDs
def prepare_tables(grids, output):
    table, flow = apply_quality_rules(build_grid_table(grids))
    table.to_csv(output / "all_grids.csv", index=False, float_format="%.12f")
    flow.to_csv(output / "sample_flow.csv", index=False)
    frames = {}
    for role in ["development", "holdout"]:
        frame = table[table.quality_pass & (table.role == role)].copy()
        path = output / (role + ".csv")
        frame.to_csv(path, index=False, float_format="%.12f")
        # Match the 12-decimal CSV boundary used before the original model fits.
        frames[role] = pd.read_csv(path).set_index("grid_id")
    development, holdout = frames["development"], frames["holdout"]
    assert len(development) == 1380 and len(holdout) == 308
    assert (~table.quality_pass).sum() == 3
    assert not set(development.index) & set(holdout.index)
    assert not set(development.block_id) & set(holdout.block_id)
    assert holdout.easting_min.min() - (development.easting_min.max() + 300) >= GAP
    for frame in frames.values():
        assert frame.index.is_unique
        assert np.isfinite(frame[FEATURES_B + [TARGET]]).all().all()
        np.testing.assert_allclose(frame.grid_area_m2, 90000, atol=1e-6, rtol=0)
        fractions = frame[[name + "_fraction" for name in CLASS_NAMES]]
        np.testing.assert_allclose(fractions.sum(axis=1), 1, atol=1e-10, rtol=0)
        assert ((fractions >= 0) & (fractions <= 1)).all().all()
        assert frame.largest_patch_vegetation_fraction.between(0, 1).all()
        assert frame.distance_to_water_m.between(0, 3000).all()
    splits = []
    for fold in range(4):
        low, high = FOLD_BOUNDARIES[fold:fold + 2]
        validation = development.cv_fold == fold
        far = ((development.northing_min + 300 <= low - GAP) |
               (development.northing_min >= high + GAP))
        training = ~validation & far
        buffer = ~validation & ~training
        assert not set(development[training].block_id) & set(development[validation].block_id)
        splits.append({"fold": fold, "train_ids": development.index[training].tolist(),
                       "validation_ids": development.index[validation].tolist(),
                       "buffer_ids": development.index[buffer].tolist()})
    save_json(output / "cv_splits.json", splits)
    return table, development, holdout


# %% 6. Fit seven models using only development rows and frozen choices
def predict(bundle, frame):
    """Apply saved training transformations; return predictions in degrees C."""
    model = bundle["model"]
    if bundle["family"] == "mean":
        return model.predict(np.zeros((len(frame), 1)))
    X = frame[bundle["columns"]]
    if bundle["family"] == "nn":
        scaled = model.predict(bundle["x_scaler"].transform(X)).reshape(-1, 1)
        return bundle["y_scaler"].inverse_transform(scaled).ravel()
    return model.predict(X)


def train_models(development, choices, output):
    """No holdout argument: test rows cannot fit scalers or choose epochs here."""
    models = {}
    curves = []
    model_dir = output / "models"
    model_dir.mkdir()
    for name in MODEL_ORDER:
        choice = choices[name]
        family = choice["family"]
        X = development[choice["columns"]]
        y = development[TARGET]
        bundle = {**choice, "n_train": len(development)}
        if family == "mean":
            model = DummyRegressor(**choice["parameters"])
            model.fit(np.zeros((len(development), 1)), y)
        elif family == "ols":
            model = Pipeline([("scaler", StandardScaler()),
                              ("regression", LinearRegression(**choice["parameters"]))])
            model.fit(X, y)
        elif family == "rf":
            model = RandomForestRegressor(**choice["parameters"])
            model.fit(X, y)
        else:
            # Scale both inputs and target using development data only.
            xs = StandardScaler().fit(X)
            ys = StandardScaler().fit(development[[TARGET]])
            X_scaled = xs.transform(X)
            y_scaled = ys.transform(development[[TARGET]]).ravel()
            settings = choice["parameters"]
            model = MLPRegressor(
                hidden_layer_sizes=(settings["hidden_units"],), alpha=settings["alpha"],
                learning_rate_init=settings["learning_rate_init"],
                random_state=np.random.RandomState(choice["seed"]), **choice["fixed_parameters"])
            # A fresh generator is advanced across epochs, as in notebook 15.
            with threadpool_limits(limits=1):
                for epoch in range(1, choice["selected_epoch"] + 1):
                    model.partial_fit(X_scaled, y_scaled)
                    predicted = ys.inverse_transform(model.predict(X_scaled).reshape(-1, 1)).ravel()
                    curves.append({"model": name, "epoch": epoch,
                                   "train_mae_c": float(np.abs(predicted - y).mean())})
            assert len(model.loss_curve_) == choice["selected_epoch"]
            assert model.t_ == choice["selected_epoch"] * 1380
            bundle.update({"x_scaler": xs, "y_scaler": ys})
        bundle["model"] = model
        path = model_dir / (name + ".joblib")
        joblib.dump(bundle, path, compress=3)
        restored = joblib.load(path)
        np.testing.assert_allclose(predict(restored, development), predict(bundle, development), atol=1e-10, rtol=0)
        models[name] = restored
        print("Fitted:", name, flush=True)
    pd.DataFrame(curves).to_csv(output / "nn_training_history.csv", index=False)
    return models


# %% 7. Score the fixed A/B comparison on the same rows
def evaluate(models, frame):
    scores, predictions = [], []
    for name in MODEL_ORDER:
        predicted = predict(models[name], frame)
        observed = frame[TARGET].to_numpy()
        error = predicted - observed  # Negative means underprediction.
        assert np.isfinite(error).all()
        scores.append({"model": name, "n": len(frame),
                       "mae_c": float(np.abs(error).mean()),
                       "rmse_c": float(np.sqrt(np.mean(error ** 2))),
                       "bias_c": float(error.mean())})
        predictions.append(pd.DataFrame({"grid_id": frame.index, "model": name,
                            "observed_c": observed, "predicted_c": predicted,
                            "residual_c": error, "absolute_error_c": np.abs(error)}))
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def compare_layout(scores, predictions):
    metrics = scores.set_index("model")
    errors = predictions.pivot(index="grid_id", columns="model", values="absolute_error_c")
    comparison, changes = [], pd.DataFrame(index=errors.index)
    for family in ["ols", "rf", "nn"]:
        a, b = metrics.loc[family + "_a"], metrics.loc[family + "_b"]
        difference = errors[family + "_b"] - errors[family + "_a"]
        changes[family] = difference
        comparison.append({"family": family, "mae_a_c": a.mae_c, "mae_b_c": b.mae_c,
            "mae_b_minus_a_c": b.mae_c - a.mae_c,
            "mae_reduction_percent": 100 * (a.mae_c - b.mae_c) / a.mae_c,
            "rmse_b_minus_a_c": b.rmse_c - a.rmse_c,
            "grids_improved": int((difference < 0).sum()),
            "grids_worsened": int((difference > 0).sum()),
            "grids_unchanged": int((difference == 0).sum())})
    return pd.DataFrame(comparison), changes


# %% 8. Create readable plots with exact 300 m cells and shared color scales
def draw_cells(ax, frame, values, **kwargs):
    patches = [Rectangle((x / 1000, y / 1000), .3, .3)
               for x, y in zip(frame.easting_min, frame.northing_min)]
    collection = PatchCollection(patches, linewidth=0, **kwargs)
    if values is not None:
        collection.set_array(np.asarray(values))
    ax.add_collection(collection)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xlabel("UTM easting (km)")
    ax.set_ylabel("UTM northing (km)")
    ax.ticklabel_format(useOffset=False)
    return collection


def make_plots(table, development, holdout, scores, predictions, changes, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figures = output / "figures"
    figures.mkdir()

    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    fold_colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    legend = []
    for fold, color in enumerate(fold_colors):
        cells = table[(table.role == "development") & (table.cv_fold == fold)]
        draw_cells(axes[0], cells, None, facecolor=color)
        legend.append(Patch(color=color, label=f"Development fold {fold + 1}"))
    for role, color, label in [("holdout", "#404040", "Holdout extent"),
                               ("holdout_gap", "#C8C8C8", "300 m gap")]:
        draw_cells(axes[0], table[table.role == role], None, facecolor=color)
        legend.append(Patch(color=color, label=label))
    axes[0].set_title("Fixed geography (before quality filtering)")
    axes[0].legend(handles=legend, loc="upper left", fontsize=8)
    layer = draw_cells(axes[1], holdout, holdout[TARGET], cmap="YlOrRd")
    axes[1].set_title("Observed holdout LST: 308 eligible grids")
    fig.colorbar(layer, ax=axes[1], label="Land surface temperature (degrees C)", shrink=.75)
    fig.savefig(figures / "study_and_holdout.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].hist(development[TARGET], bins=25, color="#0072B2", edgecolor="white")
    axes[0].set(xlabel="Development LST (degrees C)", ylabel="Grid count", title="Development temperatures")
    cover = development[["tree_fraction", "grass_fraction", "shrub_fraction"]].sum(axis=1)
    axes[1].scatter(cover, development[TARGET], s=12, alpha=.4, color="#009E73")
    axes[1].set(xlabel="Vegetation fraction (trees + grass + shrub)", ylabel="LST (degrees C)",
                title="Development association, not a causal effect")
    fig.savefig(figures / "development_overview.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    palette = ["#999999", "#0072B2", "#009E73", "#0072B2", "#009E73", "#0072B2", "#009E73"]
    for ax, metric in zip(axes, ["mae_c", "rmse_c"]):
        bars = ax.bar(MODEL_LABELS, scores.set_index("model").loc[MODEL_ORDER, metric], color=palette)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set(title="Holdout " + metric.split("_")[0].upper() + " (lower is better)", ylabel="Degrees C")
        ax.set_ylim(0, scores[metric].max() * 1.16)
        ax.tick_params(axis="x", rotation=35)
    fig.savefig(figures / "holdout_model_comparison.png", dpi=180)
    plt.close(fig)

    residuals = predictions.pivot(index="grid_id", columns="model", values="residual_c").loc[holdout.index]
    limit = float(np.abs(residuals.to_numpy()).max())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(2, 4, figsize=(15, 10), layout="constrained")
    for ax, name, label in zip(axes.flat, MODEL_ORDER, MODEL_LABELS):
        layer = draw_cells(ax, holdout, residuals[name], cmap="RdBu_r", norm=norm)
        ax.set_title(label)
    axes.flat[-1].set_visible(False)
    fig.colorbar(layer, ax=list(axes.flat[:7]), label="Predicted - observed (degrees C); blue = underprediction", shrink=.7)
    fig.suptitle("Holdout residuals: one shared color scale for all models")
    fig.savefig(figures / "holdout_residual_maps.png", dpi=180)
    plt.close(fig)

    changes = changes.loc[holdout.index]
    limit = float(np.abs(changes.to_numpy()).max())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(1, 3, figsize=(13, 7), layout="constrained")
    for ax, family, label in zip(axes, ["ols", "rf", "nn"], ["OLS", "Random Forest", "Neural network"]):
        layer = draw_cells(ax, holdout, changes[family], cmap="RdBu_r", norm=norm)
        ax.set_title(label)
    fig.colorbar(layer, ax=list(axes), label="Absolute error B - A (degrees C); blue = improvement", shrink=.75)
    fig.suptitle("Layout changes prediction error: one shared color scale")
    fig.savefig(figures / "holdout_layout_change_maps.png", dpi=180)
    plt.close(fig)


# %% 9. Optionally compare the new run with the original notebook results
def verify_reference(output, development, holdout, dev_predictions, test_predictions):
    differences = {}
    for name, frame, relative in [
        ("development", development, "data/processed/study/development.csv"),
        ("holdout", holdout, "data/processed/study/holdout/holdout.csv")]:
        original = pd.read_csv(ROOT / relative).set_index("grid_id")
        assert frame.index.tolist() == original.index.tolist()
        pd.testing.assert_frame_equal(frame, original, check_exact=False, atol=1e-10, rtol=0)
        differences[name + "_features_max_abs_difference"] = float(
            np.abs(frame[FEATURES_B + [TARGET]] - original[FEATURES_B + [TARGET]]).to_numpy().max())
    assert json.loads((output / "cv_splits.json").read_text()) == json.loads(
        (ROOT / "data/processed/study/cv_splits.json").read_text())
    for name, current, relative in [
        ("development", dev_predictions, "15_final_training/development_fit_predictions.csv"),
        ("holdout", test_predictions, "16_final_holdout/holdout_predictions.csv")]:
        original = pd.read_csv(ROOT / "reports/notebooks" / relative).set_index(["grid_id", "model"]).sort_index()
        current = current.set_index(["grid_id", "model"]).sort_index()
        assert current.index.equals(original.index)
        np.testing.assert_allclose(current[["observed_c", "predicted_c"]],
                                   original[["observed_c", "predicted_c"]], atol=1e-8, rtol=0)
        differences[name + "_predictions_max_abs_difference_c"] = float(
            (current.predicted_c - original.predicted_c).abs().max())
    return differences


# %% 10. Run the finalized workflow in order
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/final_workflow",
                        help="New or empty output directory. Existing results are never overwritten.")
    parser.add_argument("--verify-reference", action="store_true",
                        help="Also compare features, splits, and predictions with the saved notebook results.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output folder is not empty. Choose a new --output directory: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print("1/5 Checking cached inputs and frozen settings", flush=True)
    choices = check_inputs()
    save_json(output / "model_choices_used.json", choices)
    print("2/5 Rebuilding grid targets and features from raw rasters", flush=True)
    grids = make_grids()
    table, development, holdout = prepare_tables(grids, output)
    print("3/5 Fitting seven models on 1,380 development grids", flush=True)
    models = train_models(development, choices, output)
    dev_scores, dev_predictions = evaluate(models, development)
    dev_scores.to_csv(output / "training_metrics.csv", index=False)
    dev_predictions.to_csv(output / "development_predictions.csv", index=False)
    print("4/5 Evaluating the same fixed comparison on 308 holdout grids", flush=True)
    scores, predictions = evaluate(models, holdout)
    comparison, changes = compare_layout(scores, predictions)
    scores.to_csv(output / "holdout_metrics.csv", index=False)
    predictions.to_csv(output / "holdout_predictions.csv", index=False)
    comparison.to_csv(output / "layout_comparison.csv", index=False)
    changes.to_csv(output / "grid_layout_error_changes.csv")
    print("5/5 Saving maps and verification summary", flush=True)
    make_plots(table, development, holdout, scores, predictions, changes, output)
    checks = {"city_grids": 1731, "development_grids": 1380, "holdout_grids": 308,
              "quality_excluded": 3, "gap_grids": 40, "final_models_fitted": 7,
              "nn_epochs": {"A": 25, "B": 78}, "new_parameter_search": False,
              "model_reload_predictions_checked": True,
              "reference_comparison_requested": args.verify_reference}
    if args.verify_reference:
        checks["reference_comparison"] = verify_reference(
            output, development, holdout, dev_predictions, predictions)
    checks["seconds"] = round(time.perf_counter() - started, 2)
    save_json(output / "run_checks.json", checks)
    print(scores.round(4).to_string(index=False), flush=True)
    print("Complete:", output, flush=True)
    print("This reproduces an already evaluated test set; it is not a new independent test.")


if __name__ == "__main__":
    main()
