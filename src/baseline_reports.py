"""Small figures for the FIRST modeling lesson: scores and out-of-fold errors."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_NAMES = {"mean":"Training-mean baseline", "ols_a":"OLS A: 7 features", "ols_b":"OLS B: 10 features"}
COLORS = {"mean":"#777777", "ols_a":"#2878a5", "ols_b":"#c86527"}


def write_lesson_example(predictions, coefficients, data, output):
    """Reuse the grid discussed before training; do not select it by model performance."""
    grid = "utm11n_421200_3723900_300"
    example = predictions[predictions.grid_id == grid]
    if example.empty:
        return
    example.to_csv(output/"lesson_grid_predictions.csv", index=False, float_format="%.12f")
    rows = []
    for name in ["ols_a", "ols_b"]:
        item = example[example.model == name].iloc[0]
        terms = coefficients[(coefficients.model == name) & (coefficients.fold == item.fold)]
        total = 0.0
        for term in terms.itertuples():
            value = 1.0 if term.term == "intercept" else float(data.loc[grid, term.term])
            contribution = value * term.coefficient_original_units
            total += contribution
            rows.append({"grid_id": grid, "fold": int(item.fold), "model": name, "term": term.term,
                         "input_value": value, "coefficient_original_units": term.coefficient_original_units,
                         "contribution_c": contribution})
        np.testing.assert_allclose(total, item.predicted_c, atol=1e-8, rtol=0)
    pd.DataFrame(rows).to_csv(output/"lesson_feature_contributions.csv", index=False, float_format="%.12f")


def create_baseline_reports(folds, predictions, summary, deltas, output, data, coefficients):
    write_lesson_example(predictions, coefficients, data, output)
    # Each dot is one geographic validation fold, not a final-test score.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name in MODEL_NAMES:
        rows = folds[folds.model==name].sort_values("fold")
        axes[0].plot(rows.fold, rows.mae_c, marker="o", color=COLORS[name], label=MODEL_NAMES[name])
    axes[0].set(xlabel="Spatial validation fold", ylabel="MAE (C)",
                title="Same validation grids; lower error is better", xticks=[0,1,2,3])
    axes[0].legend(fontsize=8)
    axes[1].bar(deltas.fold, deltas.delta_mae_b_minus_a_c,
                color=["#397d49" if value<0 else "#b54b42" for value in deltas.delta_mae_b_minus_a_c])
    axes[1].axhline(0,color="black",linewidth=.8)
    axes[1].set(xlabel="Spatial validation fold",ylabel="MAE(B) - MAE(A), C",
                title="Negative: layout features help OLS",xticks=[0,1,2,3])
    fig.suptitle("Development spatial cross-validation; final holdout unopened")
    fig.savefig(output/"cv_comparison.png",dpi=170)
    plt.close(fig)

    limits = [min(predictions.observed_c.min(),predictions.predicted_c.min())-1,
              max(predictions.observed_c.max(),predictions.predicted_c.max())+1]
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,name in zip(axes,MODEL_NAMES):
        rows = predictions[predictions.model==name]
        ax.scatter(rows.observed_c,rows.predicted_c,s=8,alpha=.35,color=COLORS[name])
        ax.plot(limits,limits,color="black",linestyle="--",linewidth=1)
        ax.set(xlabel="Observed LST (C)",ylabel="Out-of-fold prediction (C)",
               title=MODEL_NAMES[name],xlim=limits,ylim=limits)
        ax.set_aspect("equal")
    fig.suptitle("Each grid is predicted by a model that did not train on that grid")
    fig.savefig(output/"oof_predictions.png",dpi=170)
    plt.close(fig)

    limit = float(predictions.error_c.abs().max())
    fig,axes = plt.subplots(1,3,figsize=(12,6),layout="constrained")
    for ax,name in zip(axes,MODEL_NAMES):
        rows = predictions[predictions.model==name]
        scatter=ax.scatter(rows.center_x/1000,rows.center_y/1000,c=rows.error_c,
                           vmin=-limit,vmax=limit,cmap="RdBu_r",s=7,marker="s")
        ax.set(title=MODEL_NAMES[name],xlabel="UTM easting (km)",ylabel="UTM northing (km)")
        ax.set_aspect("equal")
    fig.colorbar(scatter,ax=axes,label="Predicted - observed (C); positive = too hot",shrink=.7)
    fig.suptitle("Development out-of-fold errors; shared color scale")
    fig.savefig(output/"oof_error_maps.png",dpi=170)
    plt.close(fig)

    # Keep this generated report short; the student lesson lives in docs/.
    lines=["# First baseline results","",
           "Development spatial CV only. Final holdout: NOT evaluated.",
           "Four geographic folds use the previously fixed 300 m training gaps.",
           "No tuning, feature selection, or refit on all development data was performed.","",
           "| Model | Mean fold MAE (C) | Fold MAE SD (C) | Mean fold RMSE (C) | Pooled OOF MAE (C) |",
           "|---|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {MODEL_NAMES[row.model]} | {row.mean_fold_mae_c:.4f} | {row.sd_fold_mae_c:.4f} | {row.mean_fold_rmse_c:.4f} | {row.pooled_oof_mae_c:.4f} |")
    lines += ["",f"Mean paired fold delta MAE (B - A): {deltas.delta_mae_b_minus_a_c.mean():+.4f} C.",
              f"B improves MAE in {int((deltas.delta_mae_b_minus_a_c<0).sum())} of {len(deltas)} folds.",
              "",
              "The primary average weights each fold equally. Pooled OOF scores weight each grid equally; unequal fold sizes make these differ.",
              "Fold SD describes geographic variation, not a confidence interval. The four fits have overlapping training data.",
              "Coefficients describe conditional associations, not causal cooling effects.",
              "The mean baseline ignores X and uses only each fold's training y. OLS fits squared error; MAE is its evaluation metric.",
              "StandardScaler is fitted inside each fold's Pipeline. Unregularized OLS does not generally need scaling for predictive equivalence; it provides a consistent preprocessing pattern for later models.",
              ""]
    (output/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")

