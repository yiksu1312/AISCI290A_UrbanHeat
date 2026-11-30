"""The readable main workflow: downloaded rasters -> verified tables for later training.

This module never fits a model, scaler, imputer, or feature selector.
"""
import json

import numpy as np
import pandas as pd

from .common import ROOT, save_json, sha256
from .study_data import prepare_study_geometry, download_study_rasters, study_paths
from .features import build_grid_table, apply_quality_rules, FEATURES_A, FEATURES_B, TARGET, CLASS_NAMES
from .spatial_split import make_cv_splits


def validate_pretraining(table, development, holdout, splits, plan):
    """Check the actual outputs, including the spatial gaps and excluded columns."""
    if table.grid_id.duplicated().any():
        raise ValueError("Duplicate grid IDs.")
    if not len(development) or not len(holdout):
        raise ValueError("No usable development or holdout rows.")
    if not set(FEATURES_A) < set(FEATURES_B) or TARGET in FEATURES_B:
        raise ValueError("Feature sets violate the A/B experiment.")
    forbidden = {"grid_id", "center_x", "center_y", "cv_fold", "block_id",
                 "dw_mean_top1_probability", "lst_valid_area_fraction"}
    if forbidden.intersection(FEATURES_B):
        raise ValueError("An ID, location, or quality column leaked into predictors.")
    for frame in [development, holdout]:
        if not np.isfinite(frame[FEATURES_B+[TARGET]]).all().all():
            raise ValueError("Nonfinite model-table value.")
        fractions = frame[[n+"_fraction" for n in CLASS_NAMES]]
        np.testing.assert_allclose(fractions.sum(axis=1), 1, atol=1e-12, rtol=0)
        if not ((fractions >= 0) & (fractions <= 1)).all().all():
            raise ValueError("Land-cover fraction outside [0, 1].")
        largest = frame.largest_patch_vegetation_fraction
        if not largest.between(0, 1).all():
            raise ValueError("Largest-patch fraction outside [0, 1].")
        vegetation_pixels = np.rint(
            frame[["tree_fraction", "grass_fraction", "shrub_fraction"]].sum(axis=1)*900)
        if not (frame.vegetation_patch_count <= vegetation_pixels).all():
            raise ValueError("More patches than vegetation pixels.")
        if not frame.vegetation_edge_density_m_per_ha.between(0, 1933.333334).all():
            raise ValueError("Internal edge density outside its 30x30-pixel bound.")
        if not frame.distance_to_water_m.between(0, plan["settings"]["water_distance_cap_m"]).all():
            raise ValueError("Mapped water distance outside the defined cap.")
        np.testing.assert_allclose(frame.grid_area_m2, 90000, atol=1e-6, rtol=0)
    dev_ids, test_ids = set(development.grid_id), set(holdout.grid_id)
    if dev_ids & test_ids or set(development.block_id) & set(holdout.block_id):
        raise ValueError("Development/holdout overlap.")
    split = plan["split"]
    if holdout.easting_min.min() - (development.easting_min.max()+300) < split["gap_m"]:
        raise ValueError("Insufficient development/holdout gap.")
    if holdout.easting_min.min() < plan["settings"]["split"]["previous_pilot_east_m"]:
        raise ValueError("Previously inspected pilot entered holdout.")
    all_validation = []
    indexed = development.set_index("grid_id")
    bounds = split["cv_band_boundaries_northing_m"]
    counts = []
    for item in splits:
        train, val, buffer = [set(item[k]) for k in ["train_ids", "validation_ids", "buffer_ids"]]
        if train & val or train & buffer or val & buffer or (train | val | buffer) != dev_ids:
            raise ValueError("CV roles are not a disjoint partition of development.")
        train_rows, val_rows = indexed.loc[sorted(train)], indexed.loc[sorted(val)]
        if set(train_rows.block_id) & set(val_rows.block_id):
            raise ValueError("CV train/validation share spatial blocks.")
        low, high = bounds[item["fold"]:item["fold"]+2]
        far = ((train_rows.northing_min+300 <= low-split["gap_m"]) |
               (train_rows.northing_min >= high+split["gap_m"]))
        if not far.all() or not (val_rows.cv_fold == item["fold"]).all():
            raise ValueError("CV band or gap violation.")
        all_validation += item["validation_ids"]
        counts.append({"fold": item["fold"], "train": len(train),
                       "validation": len(val), "buffer": len(buffer)})
    if len(all_validation) != len(dev_ids) or set(all_validation) != dev_ids:
        raise ValueError("Every development grid must validate exactly once.")
    return {"passed": True, "unique_ids": True, "same_rows_for_A_and_B": True,
            "no_target_or_metadata_in_X": True, "spatial_gap_m": split["gap_m"],
            "each_development_grid_validates_once": True, "cv_counts": counts}


def prepare_training(config):
    """Six visible steps, ending at model-ready data, not model fitting."""
    # 1. Lock the study boundary and location-only evaluation protocol.
    grids, plan = prepare_study_geometry(config)

    # 2. Download missing inputs, or verify hashes and reuse existing inputs offline.
    download_study_rasters(config, plan)

    # 3. Convert original pixels into a target, predictors, and quality diagnostics.
    table, area_check = build_grid_table(grids, config)

    # 4. Apply predeclared quality rules identically to experiment A and B.
    table, flow = apply_quality_rules(table, config["study"])
    development = table[table.quality_pass & (table.role == "development")].copy()
    holdout = table[table.quality_pass & (table.role == "holdout")].copy()

    # 5. Prepare reusable spatial CV IDs and verify the actual data.
    splits = make_cv_splits(development, plan["split"])
    validation = validate_pretraining(table, development, holdout, splits, plan)

    # 6. Save tables, a feature allowlist, development-only EDA, and an audit record.
    raw, processed, report = study_paths()
    (processed/"holdout").mkdir(parents=True, exist_ok=True)
    development.to_csv(processed/"development.csv", index=False, float_format="%.12f")
    holdout.to_csv(processed/"holdout/holdout.csv", index=False, float_format="%.12f")
    # The QA inventory intentionally does not expose holdout target values.
    qa_columns = ["grid_id", "role", "cv_fold", "block_id", "quality_pass", "exclusion_reasons",
                  "lst_valid_area_fraction", "dw_valid_fraction", "snow_ice_pixel_count",
                  "dem_valid_fraction", "dem_negative_pixel_count", "dw_low_confidence_fraction"]
    table[qa_columns].to_csv(processed/"quality_inventory.csv", index=False)
    excluded = table[(~table.quality_pass) | (table.role == "holdout_gap")]
    excluded[qa_columns].to_csv(processed/"excluded_grids.csv", index=False)
    flow.to_csv(report/"sample_flow.csv", index=False)
    save_json(processed/"cv_splits.json", splits)
    feature_sets = {
        "target": TARGET, "A": FEATURES_A, "B": FEATURES_B,
        "table": "development.csv", "holdout_table": "holdout/holdout.csv",
        "row_id": "grid_id", "selection": "Use these explicit lists, never all numeric columns.",
        "preprocessing": "No fitted transformations yet. Fit them within each training fold.",
        "comparison": "A and B use the SAME table rows, targets, splits, and scoring.",
    }
    save_json(processed/"feature_sets.json", feature_sets)
    from .pretraining_reports import create_reports
    report_summary = create_reports(table, development, flow, plan, report)
    save_json(report/"validation.json", {"data_checks": validation, "area_check": area_check})

    records = []
    for path in sorted(raw.rglob("manifest.json")):
        source = json.loads(path.read_text(encoding="utf-8"))
        records += source["files"]
    records.append({"path": "data/raw/study/boundary/irvine_2025.geojson",
                    "sha256": plan["boundary_sha256"]})
    output_files = [processed/"development.csv", processed/"holdout/holdout.csv",
                    processed/"cv_splits.json", processed/"feature_sets.json",
                    processed/"quality_inventory.csv", processed/"excluded_grids.csv",
                    processed/"geography_lock.json"]
    code_files = sorted((ROOT/"src").glob("*.py")) + [ROOT/"run.py", ROOT/"configs/pretraining.yaml"]
    manifest = {
        "stage": "pretraining_complete_no_models_fitted",
        "sources": records,
        "outputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p)} for p in output_files],
        "code_and_config": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p)} for p in code_files],
        "counts": {"city_full_grids": len(table), "development": len(development), "holdout": len(holdout),
                   "quality_failed": int((~table.quality_pass).sum()),
                   "holdout_gap_all": int((table.role == "holdout_gap").sum())},
        "validation": validation, "temperature_area_check": area_check,
        "holdout_target_eda_performed": False, "models_fitted": False,
        "development_diagnostics": report_summary,
    }
    save_json(processed/"pretraining_manifest.json", manifest)
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    print("Pretraining checks passed. No model has been trained.", flush=True)

