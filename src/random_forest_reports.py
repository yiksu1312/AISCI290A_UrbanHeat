"""Plots that keep outer evaluation separate from inner tuning scores."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"mean":"Training mean","ols_a":"OLS A","ols_b":"OLS B","rf_a":"RF A","rf_b":"RF B"}
COLORS = {"mean":"#888888","ols_a":"#92b4d0","ols_b":"#dcb88b","rf_a":"#24689b","rf_b":"#c65d20"}


def create_reports(folds,predictions,summary,deltas,comparison,base_folds,output):
    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    all_folds = pd.concat([base_folds,folds],ignore_index=True)
    for name in ["ols_a","ols_b","rf_a","rf_b"]:
        rows = all_folds[all_folds.model==name]
        axes[0].plot(rows.fold,rows.mae_c,marker="o",color=COLORS[name],label=NAMES[name],
                     linestyle="--" if name.startswith("ols") else "-")
    axes[0].set(title="Same four outer validation regions",xlabel="Outer spatial fold",
                ylabel="Outer MAE (C)",xticks=[0,1,2,3])
    axes[0].legend(fontsize=8)
    axes[1].bar(deltas.fold,deltas.delta_mae_b_minus_a_c,
                color=["#397d49" if value<0 else "#b44b42" for value in deltas.delta_mae_b_minus_a_c])
    axes[1].axhline(0,color="black",linewidth=.8)
    axes[1].set(title="RF layout increment: negative is improvement",
                xlabel="Outer spatial fold",ylabel="MAE(RF B) - MAE(RF A), C",xticks=[0,1,2,3])
    fig.suptitle("RF tuned inside each outer training subset; final holdout not evaluated")
    fig.savefig(output/"cv_comparison.png",dpi=170)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(9,5),layout="constrained")
    for i,row in enumerate(comparison.itertuples()):
        ax.bar(i,row.mean_fold_mae_c,color=COLORS[row.model],alpha=.7)
        values=all_folds[all_folds.model==row.model].mae_c
        ax.scatter([i-.12,i-.04,i+.04,i+.12],values,c="black",s=20,zorder=3)
        ax.text(i,row.mean_fold_mae_c+.04,f"{row.mean_fold_mae_c:.3f}",ha="center",fontsize=10)
    ax.set_xticks(range(len(comparison)),[NAMES[name] for name in comparison.model])
    ax.set(ylabel="Mean outer-fold MAE (C)",title="Development comparison; dots = individual spatial folds")
    fig.savefig(output/"model_comparison.png",dpi=170)
    plt.close(fig)

    limit=float(predictions.error_c.abs().max())
    fig,axes=plt.subplots(1,2,figsize=(9,6),layout="constrained")
    for ax,name in zip(axes,["rf_a","rf_b"]):
        rows=predictions[predictions.model==name]
        scatter=ax.scatter(rows.center_x/1000,rows.center_y/1000,c=rows.error_c,
                           cmap="RdBu_r",vmin=-limit,vmax=limit,s=8,marker="s")
        ax.set(title=NAMES[name],xlabel="UTM easting (km)",ylabel="UTM northing (km)")
        ax.set_aspect("equal")
    fig.colorbar(scatter,ax=axes,label="Predicted - observed (C)",shrink=.7)
    fig.suptitle("RF outer out-of-fold errors; same color scale")
    fig.savefig(output/"oof_error_maps.png",dpi=170)
    plt.close(fig)

    # Keep using the preselected teaching grid, regardless of whether RF helps it.
    predictions[predictions.grid_id=="utm11n_421200_3723900_300"].to_csv(
        output/"lesson_grid_predictions.csv",index=False,float_format="%.12f")
    lines=["# Random Forest A/B: nested spatial development CV","",
        "Final holdout: NOT evaluated. No global final RF parameter choice or all-development refit yet.",
        "RF parameters were selected separately for A and B using three inner spatial folds.",
        "Reported scores below come from the four outer validation regions, not the inner tuning folds.","",
        "| Model | Mean outer MAE (C) | Fold MAE SD | Mean outer RMSE (C) | Pooled OOF MAE (C) |",
        "|---|---:|---:|---:|---:|"]
    for row in comparison.itertuples():
        lines.append(f"| {NAMES[row.model]} | {row.mean_fold_mae_c:.4f} | {row.sd_fold_mae_c:.4f} | {row.mean_fold_rmse_c:.4f} | {row.pooled_oof_mae_c:.4f} |")
    lines += ["",f"RF mean paired MAE difference (B - A): {deltas.delta_mae_b_minus_a_c.mean():+.4f} C.",
        f"RF B has lower MAE in {int((deltas.delta_mae_b_minus_a_c<0).sum())} of 4 folds.","",
        "Eight candidate settings per feature set per outer fold, 200 trees per fit, fixed seed 42.",
        "Budget: 4 outer folds x 2 feature sets x (8 candidates x 3 inner folds + 1 refit) = 200 fits.",
        "Both inner and outer folds retain 300 m training gaps. No scaling or imputation is fitted.",
        "A/B share rows, targets, candidate grid, seed, trees per fit, and scoring rules. Selected settings may differ.",
        "max_features uses the same fraction of columns; its absolute number differs between 7-column A and 10-column B.",
        "Equal-weight fold averages and per-grid pooled OOF scores answer different weighting questions.",
        "Fold SD is descriptive, not a confidence interval. Results cover one scene, these regions and this modest search grid.",
        "Prediction improvement does not measure causal cooling. Low-confidence land-cover labels remain a limitation.",""]
    (output/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")

