"""Random Forest A/B with tuning separated from geographic evaluation.

Read run_random_forest() first. tune_forest() sees OUTER TRAINING rows only.
The outer validation regions and 300 m gaps are exactly those used for OLS.
"""
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid

from .common import ROOT, save_json, sha256
from .baselines import load_development, score_predictions


def make_inner_splits(outer, spatial_splits):
    """Intersect the other three spatial folds with this outer training set."""
    allowed = set(outer["train_ids"])
    result = []
    for original in spatial_splits:
        if original["fold"] == outer["fold"]:
            continue
        train = [grid for grid in original["train_ids"] if grid in allowed]
        validation = [grid for grid in original["validation_ids"] if grid in allowed]
        used = set(train) | set(validation)
        buffer = [grid for grid in outer["train_ids"] if grid not in used]
        if len(train) < 30 or len(validation) < 10:
            raise ValueError("An inner spatial fold has too few observations.")
        result.append({"fold": original["fold"], "train_ids": train,
                       "validation_ids": validation, "buffer_ids": buffer})
    return result


def check_nested_splits(data, outer, inner_splits, gap_m=300):
    """Check IDs, blocks, and physical grid-edge separation without using y."""
    allowed = set(outer["train_ids"])
    forbidden = set(outer["validation_ids"]) | set(outer["buffer_ids"])
    if allowed & forbidden:
        raise ValueError("Outer training overlaps validation or its gap.")
    validation_seen = []
    counts = []
    for split in inner_splits:
        lists = [split[key] for key in ["train_ids", "validation_ids", "buffer_ids"]]
        train, val, buffer = [set(items) for items in lists]
        if any(len(items) != len(set(items)) for items in lists):
            raise ValueError("Duplicate IDs in an inner role.")
        if train & val or train & buffer or val & buffer or (train | val | buffer) != allowed:
            raise ValueError("Inner roles must partition only the outer training rows.")
        if (train | val | buffer) & forbidden:
            raise ValueError("An outer validation/gap row entered tuning.")
        training, validation = data.loc[lists[0]], data.loc[lists[1]]
        if set(training.block_id) & set(validation.block_id):
            raise ValueError("Inner train and validation share a spatial block.")
        # The bands are horizontal: their vertical edge distance is sufficient.
        for northing in validation.northing_min.unique():
            separation = np.maximum(training.northing_min-(northing+300),
                                    northing-(training.northing_min+300))
            if (separation < gap_m).any():
                raise ValueError("Inner training is too close to validation.")
        validation_seen += lists[1]
        counts.append({"inner_fold":split["fold"],"train":len(train),
                       "validation":len(val),"buffer":len(buffer)})
    if len(validation_seen) != len(allowed) or set(validation_seen) != allowed:
        raise ValueError("Each outer training grid must validate once during tuning.")
    return counts


def choose_candidate(candidate_scores):
    """Lowest mean inner MAE wins; exact ties use the saved candidate order."""
    if candidate_scores.empty or not np.isfinite(candidate_scores.mean_inner_mae_c).all():
        raise ValueError("Missing candidate scores.")
    return int(candidate_scores.sort_values(
        ["mean_inner_mae_c", "candidate_id"], kind="stable").iloc[0].candidate_id)


def tune_forest(training_data, columns, target, inner_splits, candidates, fixed_parameters):
    """Try the same candidates for A/B; no outer validation data are accepted."""
    scores = []
    for candidate_id, parameters in enumerate(candidates):
        for split in inner_splits:
            train = training_data.loc[split["train_ids"]]
            validation = training_data.loc[split["validation_ids"]]
            model = RandomForestRegressor(**fixed_parameters, **parameters)
            model.fit(train[columns], train[target])
            predicted = model.predict(validation[columns])
            scores.append({"candidate_id":candidate_id, "inner_fold":split["fold"],
                "n_train":len(train), "n_validation":len(validation),
                **score_predictions(validation[target], predicted)})
    details = pd.DataFrame(scores)
    means = details.groupby("candidate_id", sort=True).agg(
        mean_inner_mae_c=("mae_c","mean"), mean_inner_rmse_c=("rmse_c","mean"),
        n_inner_folds=("inner_fold","size")).reset_index()
    best_id = choose_candidate(means)
    means["selected"] = means.candidate_id == best_id
    return candidates[best_id], best_id, details, means


def score_summary(folds, predictions):
    """Keep the same equal-fold primary metric as the baseline experiment."""
    rows = []
    for name in ["rf_a", "rf_b"]:
        metrics = folds[folds.model == name]
        oof = predictions[predictions.model == name]
        pooled = score_predictions(oof.observed_c, oof.predicted_c)
        rows.append({"model":name, "n_validation_total":len(oof), "n_folds":len(metrics),
            "mean_fold_mae_c":float(metrics.mae_c.mean()),
            "sd_fold_mae_c":float(metrics.mae_c.std(ddof=1)),
            "mean_fold_rmse_c":float(metrics.rmse_c.mean()),
            "pooled_oof_mae_c":pooled["mae_c"], "pooled_oof_rmse_c":pooled["rmse_c"]})
    a = folds[folds.model=="rf_a"].set_index("fold")
    b = folds[folds.model=="rf_b"].set_index("fold").loc[a.index]
    deltas = pd.DataFrame({"fold":a.index, "mae_a_c":a.mae_c.values, "mae_b_c":b.mae_c.values,
        "delta_mae_b_minus_a_c":b.mae_c.values-a.mae_c.values,
        "delta_rmse_b_minus_a_c":b.rmse_c.values-a.rmse_c.values})
    return pd.DataFrame(rows), deltas


def load_baseline_comparison(config, current_inputs):
    """Only compare saved OLS scores if their development inputs still match."""
    folder = ROOT/config["baseline_directory"]
    manifest = json.loads((folder/"run_manifest.json").read_text(encoding="utf-8"))
    if manifest["inputs"] != current_inputs:
        raise ValueError("OLS and RF inputs differ; scores would not be comparable.")
    expected = {item["path"]:item["sha256"] for item in manifest["outputs"]}
    records = []
    for name in ["summary.csv", "fold_metrics.csv", "oof_predictions.csv"]:
        path = folder/name
        key = path.relative_to(ROOT).as_posix()
        if sha256(path) != expected[key]:
            raise ValueError("Saved baseline output changed: "+name)
        records.append({"path":key,"sha256":sha256(path)})
    return (pd.read_csv(folder/"summary.csv"), pd.read_csv(folder/"fold_metrics.csv"),
            pd.read_csv(folder/"oof_predictions.csv"), records)


def run_random_forest(config):
    """Read -> lock design -> tune inside training -> score outside -> report."""
    data, features, outer_splits, inputs = load_development(config)
    base_summary, base_folds, base_predictions, base_records = load_baseline_comparison(config, inputs)
    candidates = list(ParameterGrid(config["parameter_grid"]))
    fixed = config["fixed_parameters"]
    if set(fixed) & set(config["parameter_grid"]):
        raise ValueError("A parameter cannot be both fixed and searched.")
    output = ROOT/config["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    nested = []
    audits = []
    for outer in outer_splits:
        inner = make_inner_splits(outer, outer_splits)
        counts = check_nested_splits(data, outer, inner)
        nested.append({"outer_fold":outer["fold"],"inner_splits":inner})
        audits.append({"outer_fold":outer["fold"],"inner_counts":counts,
                       "outer_validation_excluded_from_tuning":True,"minimum_gap_m":300})
    expected_fits = 2*sum(len(candidates)*len(item["inner_splits"])+1 for item in nested)
    protocol = {"experiment":config["experiment"],"inputs":inputs,
        "baseline_comparison_inputs":base_records,
        "features":{"A":features["A"],"B":features["B"]},
        "fixed_parameters":fixed, "candidates":candidates,
        "estimator_defaults":RandomForestRegressor().get_params(),
        "selection":"Lowest unweighted mean inner-fold MAE; tie: lowest candidate_id.",
        "evaluation":"Fixed four outer spatial folds; identical to OLS.",
        "tuning":"Three buffered spatial folds inside each outer training subset.",
        "expected_fit_count":expected_fits, "holdout_read":False,
        "all_development_final_parameters_selected":False, "refit_on_all_development":False}
    lock = output/"experiment_protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        raise ValueError("RF design/inputs changed. Use a new experiment directory.")
    save_json(lock, protocol)  # Freeze before seeing RF errors.
    save_json(output/"nested_splits.json", nested)
    save_json(output/"split_audit.json", audits)

    metrics, prediction_parts, selected, detail_parts, candidate_parts = [], [], [], [], []
    fit_count = 0
    for outer, nested_item in zip(outer_splits, nested):
        fold = outer["fold"]
        train = data.loc[outer["train_ids"]]
        validation = data.loc[outer["validation_ids"]]
        for feature_set in ["A", "B"]:
            name = "rf_"+feature_set.lower()
            columns = features[feature_set]
            parameters, best_id, details, means = tune_forest(
                train, columns, features["target"], nested_item["inner_splits"], candidates, fixed)
            fit_count += len(details)
            details.insert(0,"model",name)
            details.insert(0,"outer_fold",fold)
            means.insert(0,"model",name)
            means.insert(0,"outer_fold",fold)
            detail_parts.append(details)
            candidate_parts.append(means)
            selected.append({"outer_fold":fold,"model":name,"candidate_id":best_id,
                             "parameters":parameters,"inner_mean_mae_c":
                             float(means.loc[means.selected,"mean_inner_mae_c"].iloc[0])})
            # Refit selected settings on ALL this outer training subset, then score.
            model = RandomForestRegressor(**fixed, **parameters)
            model.fit(train[columns], train[features["target"]])
            fit_count += 1
            predicted = model.predict(validation[columns])
            train_scores = score_predictions(train[features["target"]], model.predict(train[columns]))
            metrics.append({"fold":fold,"model":name,"n_train":len(train),
                "n_validation":len(validation),"n_buffer":len(outer["buffer_ids"]),
                "n_features":len(columns),"selected_candidate_id":best_id,
                "train_mae_c":train_scores["mae_c"],"train_rmse_c":train_scores["rmse_c"],
                **score_predictions(validation[features["target"]],predicted)})
            part = validation[["grid_id","center_x","center_y"]].copy()
            part["fold"], part["model"] = fold, name
            part["observed_c"] = validation[features["target"]].to_numpy()
            part["predicted_c"] = predicted
            part["error_c"] = part.predicted_c-part.observed_c
            part["absolute_error_c"] = part.error_c.abs()
            prediction_parts.append(part.reset_index(drop=True))
            print(f"Outer fold {fold}, {name}: tuned {len(candidates)} candidates; selected {best_id}.",flush=True)

    folds = pd.DataFrame(metrics)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    reference = base_predictions[base_predictions.model=="ols_a"].set_index("grid_id")
    for name in ["rf_a","rf_b"]:
        rows = predictions[predictions.model==name].set_index("grid_id")
        if rows.index.duplicated().any() or set(rows.index) != set(data.grid_id):
            raise ValueError("Every development grid needs one RF prediction per feature set.")
        paired = rows.loc[reference.index]
        np.testing.assert_array_equal(paired.fold, reference.fold)
        np.testing.assert_allclose(paired.observed_c, reference.observed_c, atol=1e-10, rtol=0)
    if fit_count != expected_fits:
        raise ValueError("A/B did not receive the planned fit budget.")
    summary, deltas = score_summary(folds, predictions)
    comparison = pd.concat([base_summary,summary],ignore_index=True)
    frames = {"fold_metrics.csv":folds,"oof_predictions.csv":predictions,"summary.csv":summary,
        "paired_fold_differences.csv":deltas,"inner_fold_scores.csv":pd.concat(detail_parts,ignore_index=True),
        "candidate_scores.csv":pd.concat(candidate_parts,ignore_index=True),
        "model_comparison.csv":comparison}
    for name, frame in frames.items():
        frame.to_csv(output/name,index=False,float_format="%.12f")
    save_json(output/"selected_parameters.json", selected)
    from .random_forest_reports import create_reports
    create_reports(folds,predictions,summary,deltas,comparison,base_folds,output)
    files = [*frames,"selected_parameters.json","experiment_protocol.json","nested_splits.json",
             "split_audit.json","RESULTS.md","cv_comparison.png","model_comparison.png",
             "oof_error_maps.png","lesson_grid_predictions.csv"]
    code = [ROOT/"run.py",ROOT/"src/random_forest.py",ROOT/"src/random_forest_reports.py",
            ROOT/"src/baselines.py",ROOT/"src/spatial_split.py",ROOT/"src/features.py",
            ROOT/"src/common.py",ROOT/"configs/random_forest.yaml",ROOT/"requirements-lock.txt"]
    save_json(output/"run_manifest.json",{
        "stage":"random_forest_nested_spatial_cv_complete", "inputs":inputs,
        "baseline_comparison_inputs":base_records,
        "code_and_environment":[{"path":p.relative_to(ROOT).as_posix(),"sha256":sha256(p)} for p in code],
        "python_version":platform.python_version(),"sklearn_version":sklearn.__version__,
        "outputs":[{"path":(output/name).relative_to(ROOT).as_posix(),"sha256":sha256(output/name)} for name in files],
        "actual_fit_count":fit_count,"n_fits_per_feature_set":fit_count//2,
        "holdout_read":False,"final_parameters_selected_on_all_development":False,
        "checks":{"same_outer_rows_targets_and_folds_as_OLS":True,"matched_A_B_budget":True,
                  "outer_validation_excluded_from_tuning":True,"inner_spatial_gaps_checked":True}})
    print(comparison.to_string(index=False,float_format=lambda x:f"{x:.4f}"),flush=True)
    print("RF development comparison complete. Final holdout remains unopened.",flush=True)

