"""Compare observed temperatures in grids with similar cover/environment.

Read run_layout_matching() first. The order is important:
1. Read predictors only and keep positive vegetation.
2. Find similar pairs, then select different layouts without reusing grids.
3. SAVE the pairs before reading any temperature column.
4. Attach temperatures and describe high-layout minus low-layout differences.

This is an exploratory comparison, not a causal effect or a prediction score.
"""
import json

import numpy as np
import pandas as pd

from .common import ROOT, save_json, sha256
from .features import LAYOUT_FEATURES, TARGET

ID = "grid_id"
VEGETATION = ["tree_fraction", "grass_fraction", "shrub_fraction"]
LOCATION = ["center_x", "center_y", "easting_min", "northing_min", "cv_fold"]
QUALITY = ["dw_low_confidence_fraction", "dw_mean_top1_probability", "water_distance_capped"]
CANDIDATE_COLUMNS = ["grid_id_a", "grid_id_b", "fold", "match_score", "separation_m"]
PAIR_COLUMNS = ["grid_id_low", "grid_id_high", "fold", "match_score", "separation_m"]
EPSILON = 1e-10  # Avoid losing an exact threshold to floating-point rounding.


def load_matching_features(config):
    """Load development predictors ONLY; preserve the original prepared table."""
    folder = ROOT / config["prepared_directory"]
    source = folder / "development.csv"
    manifest = json.loads((folder / "pretraining_manifest.json").read_text(encoding="utf-8"))
    expected = {item["path"]: item["sha256"] for item in manifest["outputs"]}
    source_hash = sha256(source)
    if source_hash != expected[source.relative_to(ROOT).as_posix()]:
        raise ValueError("Prepared development data changed; investigate before matching.")
    controls = [name for name in config["calipers"] if name != "vegetation_fraction"]
    columns = list(dict.fromkeys([ID, "role", "quality_pass"] + LOCATION + QUALITY + controls + LAYOUT_FEATURES))
    data = pd.read_csv(source, usecols=columns)  # TARGET is deliberately absent.
    if data[ID].duplicated().any() or not data.role.eq("development").all():
        raise ValueError("Expected unique development grids only.")
    if not data.quality_pass.eq(True).all():
        raise ValueError("A development row failed its existing quality rules.")
    data["vegetation_fraction"] = data[VEGETATION].sum(axis=1)
    numeric = list(config["calipers"]) + LAYOUT_FEATURES + LOCATION
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Matching inputs must be finite.")
    positive = data.loc[data.vegetation_fraction > 0].copy()
    positive = positive.sort_values(ID).reset_index(drop=True)
    counts = {"development_grids": len(data), "zero_vegetation_grids": len(data)-len(positive),
              "positive_vegetation_grids": len(positive)}
    return positive, counts, source_hash


def find_candidates(features, calipers, maximum_separation, maximum_ratio):
    """Find pairs close on EVERY control, in the same spatial region.

    Score = mean(control gap / allowed gap) + distance / allowed distance.
    A lower score means a closer match. Temperature and layout do not enter it.
    """
    if TARGET in features.columns:
        raise ValueError("Do not pass temperatures into matching.")
    controls = list(calipers)
    tolerances = pd.Series(calipers, dtype=float)
    if (tolerances <= 0).any() or maximum_separation <= 0 or maximum_ratio < 1:
        raise ValueError("Matching tolerances must be positive and ratio >= 1.")
    data = features.sort_values(ID).reset_index(drop=True)
    rows = []
    for i in range(len(data)):
        first = data.iloc[i]
        others = data.iloc[i+1:]  # Each unordered pair is considered once.
        gaps = (others[controls] - first[controls]).abs().astype(float)
        distance = np.hypot(others.center_x-first.center_x, others.center_y-first.center_y)
        ratio = np.maximum(others.vegetation_fraction, first.vegetation_fraction) / np.minimum(
            others.vegetation_fraction, first.vegetation_fraction)
        keep = (gaps.le(tolerances+EPSILON).all(axis=1)
                & others.cv_fold.eq(first.cv_fold)
                & distance.le(maximum_separation+EPSILON)
                & ratio.le(maximum_ratio+EPSILON))
        for j in others.index[keep]:
            score = float((gaps.loc[j]/tolerances).mean() + distance.loc[j]/maximum_separation)
            rows.append({"grid_id_a": first[ID], "grid_id_b": data.loc[j, ID],
                         "fold": int(first.cv_fold), "match_score": score,
                         "separation_m": float(distance.loc[j])})
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS).sort_values(
        ["match_score", "grid_id_a", "grid_id_b"]).reset_index(drop=True)


def select_pairs(candidates, features, metric, minimum_contrast):
    """Greedy matching: take the closest eligible pair, then mark both grids used.

    High/low refer ONLY to this metric, not to a predefined layout category.
    Other layout metrics may change too. This is not an isolated metric effect.
    """
    if TARGET in features.columns:
        raise ValueError("Pair selection must not receive temperatures.")
    values = features.set_index(ID)[metric]
    eligible = candidates.copy()
    difference = eligible.grid_id_b.map(values) - eligible.grid_id_a.map(values)
    eligible = eligible.loc[difference.abs() >= minimum_contrast-EPSILON]
    eligible = eligible.sort_values(["match_score", "grid_id_a", "grid_id_b"])
    used, rows = set(), []
    for pair in eligible.itertuples(index=False):
        if pair.grid_id_a in used or pair.grid_id_b in used:
            continue
        low, high = sorted([pair.grid_id_a, pair.grid_id_b], key=lambda grid: values[grid])
        rows.append({"grid_id_low": low, "grid_id_high": high, "fold": pair.fold,
                     "match_score": pair.match_score, "separation_m": pair.separation_m})
        used.update([low, high])
    return pd.DataFrame(rows, columns=PAIR_COLUMNS), len(eligible)


def describe_pair_features(pairs, features, config):
    """Make a small pair table and a long, readable covariate audit table."""
    lookup = features.set_index(ID)
    result = pairs.copy()
    for name in ["vegetation_fraction"] + LAYOUT_FEATURES + QUALITY:
        result[name+"_low"] = result.grid_id_low.map(lookup[name])
        result[name+"_high"] = result.grid_id_high.map(lookup[name])
    rows = []
    for pair in result.itertuples(index=False):
        multiplier = config["profiles"][pair.profile]
        for feature, tolerance in config["calipers"].items():
            low = float(lookup.loc[pair.grid_id_low, feature])
            high = float(lookup.loc[pair.grid_id_high, feature])
            limit = tolerance*multiplier
            rows.append({"pair_id": pair.pair_id, "profile": pair.profile, "metric": pair.metric,
                         "feature": feature, "low_value": low, "high_value": high,
                         "difference_high_minus_low": high-low, "allowed_gap": limit,
                         "gap_fraction_of_limit": abs(high-low)/limit})
    columns = ["pair_id", "profile", "metric", "feature", "low_value", "high_value",
               "difference_high_minus_low", "allowed_gap", "gap_fraction_of_limit"]
    return result, pd.DataFrame(rows, columns=columns)


def attach_temperatures(pairs, temperature):
    """Positive difference = the HIGH-metric grid is warmer; negative = cooler."""
    if temperature[ID].duplicated().any():
        raise ValueError("Temperature IDs must be unique.")
    lookup = temperature.set_index(ID)[TARGET]
    result = pairs.copy()
    result["temperature_low_c"] = result.grid_id_low.map(lookup)
    result["temperature_high_c"] = result.grid_id_high.map(lookup)
    result["temperature_difference_c"] = result.temperature_high_c-result.temperature_low_c
    if not np.isfinite(result[["temperature_low_c", "temperature_high_c"]].to_numpy()).all():
        raise ValueError("Every selected grid needs a valid temperature.")
    return result


def difference_summary(pairs):
    """Descriptive statistics only: no independent-pair p-values or confidence intervals."""
    values = pairs.temperature_difference_c
    return {"n_pairs": len(values), "mean_difference_c": values.mean(),
            "median_difference_c": values.median(),
            "high_metric_cooler_pairs": int((values < 0).sum()),
            "high_metric_warmer_pairs": int((values > 0).sum()),
            "equal_temperature_pairs": int((values == 0).sum())}


def summarize_pairs(pairs, config):
    """Show each matching profile, a vegetation sensitivity subset, and each region."""
    summaries, regions = [], []
    for profile in config["profiles"]:
        for metric in config["layout_contrasts"]:
            group = pairs[(pairs.profile == profile) & (pairs.metric == metric)]
            threshold = config["sensitivity_minimum_vegetation_fraction"]
            enough = group[(group.vegetation_fraction_low >= threshold-EPSILON)
                           & (group.vegetation_fraction_high >= threshold-EPSILON)]
            for label, part in [("all_selected", group), (f"both_vegetation_at_least_{threshold*100:g}pct", enough)]:
                summaries.append({"profile": profile, "metric": metric, "subset": label,
                                  **difference_summary(part)})
            for fold in range(4):
                regions.append({"profile": profile, "metric": metric, "fold": fold,
                                **difference_summary(group[group.fold == fold])})
    return pd.DataFrame(summaries), pd.DataFrame(regions)


def run_layout_matching(config):
    """Run in teaching order: predictors -> pairs -> temperatures -> interpretation."""
    # 1. Keep only development grids with mapped trees, grass or shrub.
    features, counts, source_hash = load_matching_features(config)
    output = ROOT/config["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"config": config, "counts": counts, "development_sha256": source_hash,
                "selection_inputs": "Predictors and location only; no temperature column",
                "design_status": "Exploratory after earlier development analyses; not preregistered",
                "primary_comparison": "strict / largest_patch_vegetation_fraction",
                "interpretation": "Observed matched-sample association, not causal cooling",
                "reuse_rule": "No reuse within profile/metric; reuse across comparisons is allowed",
                "example_rule": "First strict primary pairs in matching-score order",
                "uncertainty": "Descriptive only; nearby pairs can remain spatially dependent"}
    lock = output/"matching_protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Rules or data changed. Use a new output directory for a new analysis.")
    save_json(lock, protocol)
    features.to_csv(output/"vegetated_grids_features.csv", index=False)

    # 2. Compare each layout metric separately with the same fixed matching rules.
    all_pairs, flows = [], []
    for profile, multiplier in config["profiles"].items():
        limits = {name: value*multiplier for name, value in config["calipers"].items()}
        candidates = find_candidates(features, limits, config["maximum_separation_m"]*multiplier,
                                     config["maximum_vegetation_ratio"])
        candidates.to_csv(output/f"{profile}_candidate_pairs.csv", index=False)
        for metric, minimum_contrast in config["layout_contrasts"].items():
            selected, eligible_count = select_pairs(candidates, features, metric, minimum_contrast)
            selected["profile"], selected["metric"] = profile, metric
            selected["pair_id"] = [f"{profile}_{metric}_{i+1:03d}" for i in range(len(selected))]
            all_pairs.append(selected)
            flows.append({"profile": profile, "metric": metric, "input_grids": len(features),
                          "similar_candidate_pairs": len(candidates), "layout_eligible_pairs": eligible_count,
                          "selected_pairs": len(selected), "selected_grids": 2*len(selected),
                          "unmatched_grids": len(features)-2*len(selected)})
    pairs, covariates = describe_pair_features(pd.concat(all_pairs, ignore_index=True), features, config)
    pairs.to_csv(output/"pairs_before_temperature.csv", index=False)
    covariates.to_csv(output/"pair_covariates.csv", index=False)
    flow = pd.DataFrame(flows)
    flow.to_csv(output/"matching_flow.csv", index=False)
    examples = pairs[(pairs.profile == "strict") & (pairs.metric == config["primary_metric"])].head(
        config["number_of_example_pairs"])
    examples.to_csv(output/"examples_selected_before_temperature.csv", index=False)
    pair_hash = sha256(output/"pairs_before_temperature.csv")
    if not covariates.gap_fraction_of_limit.le(1+EPSILON).all():
        raise ValueError("A selected pair exceeds a covariate limit.")
    print(flow[["profile", "metric", "selected_pairs"]].to_string(index=False), flush=True)

    # 3. Only now read temperatures and attach them to the saved pairs.
    source = ROOT/config["prepared_directory"]/"development.csv"
    temperature = pd.read_csv(source, usecols=[ID, TARGET])
    results = attach_temperatures(pairs, temperature)
    results.to_csv(output/"pair_results.csv", index=False)
    summary, regions = summarize_pairs(results, config)
    summary.to_csv(output/"summary.csv", index=False)
    regions.to_csv(output/"by_spatial_region.csv", index=False)

    # 4. Report every comparison and show examples chosen before temperature inspection.
    from .layout_matching_reports import create_matching_reports
    create_matching_reports(features, results, covariates, summary, regions, flow, examples, config, output)
    save_json(output/"run_checks.json", {**counts, "pair_selection_sha256": pair_hash,
              "saved_pairs_unchanged_after_temperature": sha256(output/"pairs_before_temperature.csv") == pair_hash,
              "development_input_unchanged": sha256(source) == source_hash,
              "maximum_covariate_gap_fraction": float(covariates.gap_fraction_of_limit.max()),
              "holdout_loaded": False, "temperature_used_to_select_pairs": False,
              "code_sha256": {name: sha256(ROOT/name) for name in
                  ["src/layout_matching.py", "src/layout_matching_reports.py", "run.py"]}})
    print(summary.to_string(index=False), flush=True)
