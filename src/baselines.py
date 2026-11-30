"""First models: training-mean baseline and ordinary least squares A/B.

Only development.csv is read. The final holdout stays unopened.
Read run_baselines() first, then fit_and_predict(), then the reporting module.
"""
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import ROOT, save_json, sha256
from .features import FEATURES_A, FEATURES_B, TARGET
from .spatial_split import make_cv_splits


def load_development(config):
    """Verify prepared DEVELOPMENT inputs; never load the holdout table."""
    folder = ROOT / config["prepared_directory"]
    paths = {name: folder/name for name in
             ["development.csv", "feature_sets.json", "cv_splits.json", "geography_lock.json"]}
    manifest_path = folder/"pretraining_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {item["path"]: item["sha256"] for item in manifest["outputs"]}
    for path in paths.values():
        key = path.relative_to(ROOT).as_posix()
        if sha256(path) != expected[key]:
            raise ValueError("Prepared input changed: " + key)
    data = pd.read_csv(paths["development.csv"])
    features = json.loads(paths["feature_sets.json"].read_text(encoding="utf-8"))
    splits = json.loads(paths["cv_splits.json"].read_text(encoding="utf-8"))
    geography = json.loads(paths["geography_lock.json"].read_text(encoding="utf-8"))
    if features["A"] != FEATURES_A or features["B"] != FEATURES_B or features["target"] != TARGET:
        raise ValueError("Feature/target lists differ from the prepared experiment.")
    if data.grid_id.duplicated().any() or not data.role.eq("development").all():
        raise ValueError("Expected unique development rows only.")
    if not data.quality_pass.eq(True).all() or not np.isfinite(data[FEATURES_B+[TARGET]]).all().all():
        raise ValueError("Development data fail the prepared quality rules.")
    if splits != make_cv_splits(data, geography["split"]):
        raise ValueError("Saved fold IDs disagree with the fixed spatial protocol.")
    records = [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p)}
               for p in [*paths.values(), manifest_path]]
    return data.set_index("grid_id", drop=False), features, splits, records


def score_predictions(y_true, y_pred):
    """Both errors are in Celsius. RMSE gives large errors more influence."""
    actual, predicted = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Expected matching nonempty vectors.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Cannot score missing or infinite values.")
    error = predicted-actual
    return {"mae_c": float(np.abs(error).mean()),
            "rmse_c": float(np.sqrt(np.square(error).mean()))}


def fit_and_predict(train, validation, columns, target, kind):
    """Learn everything from train; validation supplies X only to predict()."""
    X_train, y_train = train[columns], train[target]
    X_validation = validation[columns]
    if kind == "mean":
        model = DummyRegressor(strategy="mean")
    elif kind == "ols":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regression", LinearRegression(fit_intercept=True)),
        ])
    else:
        raise ValueError("Unknown baseline model: " + kind)
    model.fit(X_train, y_train)
    predictions = model.predict(X_validation)
    training_predictions = model.predict(X_train)
    return model, predictions, training_predictions


def coefficient_rows(model, columns, fold, name):
    """Save the fitted equation and the training-only scaling parameters."""
    scaler = model.named_steps["scaler"]
    regression = model.named_steps["regression"]
    raw_coefficients = regression.coef_/scaler.scale_
    raw_intercept = float(regression.intercept_-np.dot(raw_coefficients, scaler.mean_))
    rows = [{"fold": fold, "model": name, "term": "intercept",
             "coefficient_original_units": raw_intercept,
             "coefficient_standardized_x": float(regression.intercept_),
             "training_mean": None, "training_scale": None}]
    for i, column in enumerate(columns):
        rows.append({"fold": fold, "model": name, "term": column,
                     "coefficient_original_units": float(raw_coefficients[i]),
                     "coefficient_standardized_x": float(regression.coef_[i]),
                     "training_mean": float(scaler.mean_[i]),
                     "training_scale": float(scaler.scale_[i])})
    return rows


def evaluate_folds(data, features, splits):
    """Fit three models in each fixed fold; each row is predicted out of fold."""
    specs = [("mean", "mean", features["A"]),
             ("ols_a", "ols", features["A"]),
             ("ols_b", "ols", features["B"])]
    metrics, predictions, coefficients, audits = [], [], [], []
    for split in splits:
        fold = split["fold"]
        train = data.loc[split["train_ids"]]
        validation = data.loc[split["validation_ids"]]
        for name, kind, columns in specs:
            model, predicted, train_predicted = fit_and_predict(
                train, validation, columns, features["target"], kind)
            scores = score_predictions(validation[features["target"]], predicted)
            train_scores = score_predictions(train[features["target"]], train_predicted)
            metrics.append({"fold": fold, "model": name, "n_train": len(train),
                "n_validation": len(validation), "n_buffer": len(split["buffer_ids"]),
                "n_features": 0 if kind=="mean" else len(columns),
                "train_mae_c": train_scores["mae_c"], "train_rmse_c": train_scores["rmse_c"],
                **scores})
            part = validation[["grid_id", "center_x", "center_y"]].copy()
            part["fold"], part["model"] = fold, name
            part["observed_c"] = validation[features["target"]].to_numpy()
            part["predicted_c"] = predicted
            part["error_c"] = part.predicted_c-part.observed_c  # Positive = too hot.
            part["absolute_error_c"] = part.error_c.abs()
            predictions.append(part.reset_index(drop=True))
            audit = {"fold": fold, "model": name,
                     "training_target_mean_c": float(train[features["target"]].mean())}
            if kind == "mean":
                np.testing.assert_allclose(predicted, audit["training_target_mean_c"], atol=1e-12)
                audit["baseline_matches_training_mean"] = True
            else:
                scaler = model.named_steps["scaler"]
                np.testing.assert_allclose(scaler.mean_, train[columns].mean(), atol=1e-12, rtol=1e-12)
                coefficients += coefficient_rows(model, columns, fold, name)
                regression = model.named_steps["regression"]
                audit.update({"scaler_uses_training_rows_only": True,
                              "training_design_rank": int(regression.rank_),
                              "feature_count": len(columns),
                              "constant_training_features": [c for c in columns if train[c].nunique()==1],
                              "largest_to_smallest_singular_ratio":
                                  float(regression.singular_[0]/regression.singular_[-1])
                                  if regression.singular_[-1] > 0 else None})
            audits.append(audit)
        print(f"Completed fold {fold}: {len(train)} training / {len(validation)} validation grids.", flush=True)
    predicted_table = pd.concat(predictions, ignore_index=True)
    for name, _, _ in specs:
        rows = predicted_table[predicted_table.model == name]
        if rows.grid_id.duplicated().any() or set(rows.grid_id) != set(data.grid_id):
            raise ValueError("Each development row must be predicted exactly once per model.")
    paired = predicted_table.pivot(index="grid_id", columns="model", values="observed_c")
    np.testing.assert_allclose(paired["mean"], paired["ols_a"], atol=0, rtol=0)
    np.testing.assert_allclose(paired["ols_a"], paired["ols_b"], atol=0, rtol=0)
    return pd.DataFrame(metrics), predicted_table, pd.DataFrame(coefficients), audits


def summarize_scores(fold_metrics, predictions):
    """Primary: equal-weight fold average. Also show pooled out-of-fold errors."""
    rows = []
    for name in ["mean", "ols_a", "ols_b"]:
        folds = fold_metrics[fold_metrics.model == name]
        pooled = predictions[predictions.model == name]
        pooled_scores = score_predictions(pooled.observed_c, pooled.predicted_c)
        rows.append({"model": name, "n_validation_total": len(pooled), "n_folds": len(folds),
            "mean_fold_mae_c": float(folds.mae_c.mean()),
            "sd_fold_mae_c": float(folds.mae_c.std(ddof=1)),
            "mean_fold_rmse_c": float(folds.rmse_c.mean()),
            "pooled_oof_mae_c": pooled_scores["mae_c"],
            "pooled_oof_rmse_c": pooled_scores["rmse_c"]})
    summary = pd.DataFrame(rows)
    a = fold_metrics[fold_metrics.model=="ols_a"].set_index("fold")
    b = fold_metrics[fold_metrics.model=="ols_b"].set_index("fold")
    deltas = pd.DataFrame({"fold": a.index, "mae_a_c": a.mae_c.values,
        "mae_b_c": b.loc[a.index].mae_c.values,
        "delta_mae_b_minus_a_c": b.loc[a.index].mae_c.values-a.mae_c.values,
        "delta_rmse_b_minus_a_c": b.loc[a.index].rmse_c.values-a.rmse_c.values})
    return summary, deltas


def run_baselines(config):
    """The entire first modeling step: read -> fit folds -> score -> save."""
    # 1. Read verified development data and the already fixed fold lists.
    data, features, splits, inputs = load_development(config)
    output = ROOT/config["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"experiment": config["experiment"], "inputs": inputs,
                "models": ["training_mean", "StandardScaler + OLS_A", "StandardScaler + OLS_B"],
                "feature_sets": {"A": features["A"], "B": features["B"]},
                "primary_score": "Unweighted mean of four spatial-fold MAEs (C)",
                "secondary_scores": ["mean fold RMSE (C)", "pooled OOF MAE and RMSE (C)"],
                "tuning": "None: fixed mean baseline and unregularized OLS",
                "sample_weighting": "Each grid has equal weight within a fold.",
                "holdout_read": False, "refit_on_all_development": False}
    lock = output/"experiment_protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Baseline protocol/inputs changed. Use a new experiment output directory.")
    save_json(lock, protocol)  # Written before viewing any model scores.

    # 2. Fit each fold with its own scaler/model, then predict its validation rows.
    folds, predictions, coefficients, audits = evaluate_folds(data, features, splits)

    # 3. Compare A and B on the same validation rows.
    summary, deltas = summarize_scores(folds, predictions)

    # 4. Save transparent outputs, including every out-of-fold prediction.
    outputs = {"fold_metrics.csv": folds, "oof_predictions.csv": predictions,
               "coefficients.csv": coefficients, "summary.csv": summary,
               "paired_fold_differences.csv": deltas}
    for name, frame in outputs.items():
        frame.to_csv(output/name, index=False, float_format="%.12f")
    save_json(output/"fit_audit.json", audits)
    from .baseline_reports import create_baseline_reports
    create_baseline_reports(folds, predictions, summary, deltas, output, data, coefficients)
    report_files = list(outputs) + ["fit_audit.json", "experiment_protocol.json", "RESULTS.md",
        "cv_comparison.png", "oof_predictions.png", "oof_error_maps.png",
        "lesson_grid_predictions.csv", "lesson_feature_contributions.csv"]
    tracked = [ROOT/"run.py", ROOT/"src/baselines.py", ROOT/"src/baseline_reports.py",
               ROOT/"src/features.py", ROOT/"src/spatial_split.py", ROOT/"src/common.py",
               ROOT/"configs/baselines.yaml", ROOT/"requirements-lock.txt"]
    save_json(output/"run_manifest.json", {
        "stage": "first_development_cv_models_complete", "inputs": inputs,
        "code_and_environment": [{"path":p.relative_to(ROOT).as_posix(),"sha256":sha256(p)} for p in tracked],
        "python_version": platform.python_version(), "sklearn_version": sklearn.__version__,
        "outputs": [{"path": (output/name).relative_to(ROOT).as_posix(),
                     "sha256": sha256(output/name)} for name in report_files if (output/name).exists()],
        "holdout_read": False, "hyperparameter_search_performed": False,
        "n_fits": len(splits)*3, "n_oof_rows_per_model": len(data),
        "checks": {"same_validation_rows_and_targets":True,
                   "each_development_grid_predicted_once_per_model":True,
                   "scalers_and_mean_baselines_checked_against_training_rows":True}})
    print(summary.to_string(index=False, float_format=lambda x:f"{x:.4f}"), flush=True)
    print("Development spatial CV only. Final holdout has not been opened.", flush=True)

