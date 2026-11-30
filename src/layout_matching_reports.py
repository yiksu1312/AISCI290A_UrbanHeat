"""English figures and an English result sheet for the simple layout comparison."""
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .common import ROOT
from .features import CLASS_NAMES, aligned_cell, landcover_features, LAYOUT_FEATURES
from .pretraining_reports import COLORS

LABELS = {
    "largest_patch_vegetation_fraction": "Largest patch / all vegetation",
    "vegetation_patch_count": "Vegetation patch count",
    "vegetation_edge_density_m_per_ha": "Internal edge density (m/ha)",
}


def temperature_comparison(pairs, config, output):
    """One point per selected pair, with the same high-minus-low direction."""
    metrics = list(config["layout_contrasts"])
    profiles = list(config["profiles"])
    fig, axes = plt.subplots(len(profiles), len(metrics), figsize=(15, 8), sharey=True, layout="constrained")
    for r, profile in enumerate(profiles):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            group = pairs[(pairs.profile == profile) & (pairs.metric == metric)]
            y = group.temperature_difference_c.to_numpy()
            x = np.arange(1, len(group)+1)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.axhline(0, color="#777777", linewidth=1)
            ax.scatter(x, y, c=np.where(y<0, "#287d64", "#b35644"), s=32)
            if len(y):
                ax.axhline(y.mean(), color="#254f76", linestyle="--", label=f"Mean: {y.mean():+.2f} C")
                ax.legend(fontsize=9)
            ax.set(title=f"{profile.capitalize()}: {LABELS[metric]}\nn = {len(group)} pairs",
                   xlabel="Pair in matching-score order", ylabel="High minus low temperature (C)")
    fig.suptitle("Observed temperature differences after matching\nNegative = higher-metric grid is cooler; descriptive associations only", fontsize=13)
    fig.savefig(output/"paired_temperature_differences.png", dpi=170)
    plt.close(fig)


def matching_balance(covariates, config, output):
    """Display the actual gaps, not just the word 'matched'."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    names = list(config["calipers"])
    for ax, profile in zip(axes, config["profiles"]):
        rows = covariates[(covariates.profile == profile) & (covariates.metric == config["primary_metric"])]
        stats = rows.groupby("feature").gap_fraction_of_limit.agg(["mean", "max"]).reindex(names)
        ypos = np.arange(len(names))
        ax.barh(ypos, stats["mean"], color="#6097ad", label="Mean absolute gap / limit")
        ax.scatter(stats["max"], ypos, color="#1a344b", marker="|", s=120, label="Maximum gap / limit")
        ax.axvline(1, color="#b35644", linestyle="--")
        ax.set_yticks(ypos, [name.replace("_", " ") for name in names])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.1), title=f"{profile.capitalize()} largest-patch comparison",
               xlabel="Fraction of allowed difference (1 = maximum)")
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Cover and environment balance for the primary layout metric\nRelaxed limits are twice the strict limits; remaining differences are not zero", fontsize=12)
    fig.savefig(output/"matching_balance.png", dpi=170)
    plt.close(fig)


def coverage_support(features, pairs, config, output):
    """Show whether the matched subset represents the full vegetated sample."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    bins = np.linspace(0, 100, 11)
    for ax, profile in zip(axes, config["profiles"]):
        group = pairs[(pairs.profile == profile) & (pairs.metric == config["primary_metric"])]
        values = pd.concat([group.vegetation_fraction_low, group.vegetation_fraction_high])*100
        ax.hist(features.vegetation_fraction*100, bins=bins, weights=np.ones(len(features))/len(features),
                histtype="step", linewidth=2, color="#777777", label=f"All vegetated grids (n={len(features)})")
        if len(values):
            ax.hist(values, bins=bins, weights=np.ones(len(values))/len(values), alpha=.55, color="#4d9273",
                    label=f"Matched grids (n={len(values)})")
        ax.axvline(config["sensitivity_minimum_vegetation_fraction"]*100, linestyle=":", color="#333333")
        ax.set(title=f"{profile.capitalize()} largest-patch comparison", xlabel="Vegetation cover (%)",
               ylabel="Fraction of grids in each bin")
        ax.legend(fontsize=9)
    fig.suptitle("Matching supports a subset of the 629 vegetated grids", fontsize=13)
    fig.savefig(output/"matched_coverage_support.png", dpi=170)
    plt.close(fig)


def example_maps(features, pairs, examples, output):
    """Render the first strict primary pairs selected before temperature inspection."""
    folder = output/"examples"
    folder.mkdir(exist_ok=True)
    lookup = features.set_index("grid_id")
    results = pairs.set_index("pair_id")
    audit = []
    with rasterio.open(ROOT/"data/raw/study/dynamic_world/label_10m.tif") as raster:
        for number, selected in enumerate(examples.itertuples(index=False), start=1):
            pair = results.loc[selected.pair_id]
            low, high = lookup.loc[pair.grid_id_low], lookup.loc[pair.grid_id_high]
            fig, axes = plt.subplots(1, 3, figsize=(15, 6), gridspec_kw={"width_ratios":[1,1,1.25]})
            present = set()
            for ax, row, side, temperature in [(axes[0], low, "Lower share", pair.temperature_low_c),
                                                (axes[1], high, "Higher share", pair.temperature_high_c)]:
                bounds = [row.easting_min, row.northing_min, row.easting_min+300, row.northing_min+300]
                labels = aligned_cell(raster, bounds, 10)
                present.update(np.unique(labels).tolist())
                checks = landcover_features(labels)
                for feature in LAYOUT_FEATURES:
                    if not np.isclose(checks[feature], row[feature], atol=1e-9, rtol=0):
                        raise ValueError("Example raster disagrees with saved layout: " + feature)
                audit.append({"example": number, "side": side, "grid_id": row.name,
                              "temperature_c": temperature, **{f: checks[f] for f in LAYOUT_FEATURES},
                              "vegetation_pixels": int(np.isin(labels, [1,2,5]).sum())})
                rr, cc = np.indices(labels.shape)
                pd.DataFrame({"row":rr.ravel(), "column":cc.ravel(), "label":labels.ravel()}).to_csv(
                    folder/f"pair_{number:02d}_{side.split()[0].lower()}_pixels.csv", index=False)
                ax.imshow(labels, cmap=ListedColormap(COLORS), norm=BoundaryNorm(np.arange(-.5,9),9), interpolation="nearest")
                ax.set_title(f"{side}: {row.largest_patch_vegetation_fraction:.1%}\nLST = {temperature:.2f} C", fontsize=12)
                ax.set_ylabel("10 m pixel row")
                ax.set_xlabel(f"10 m pixel column\n{row.name}", fontsize=8)
            entries = [("Vegetation (%)", low.vegetation_fraction*100, high.vegetation_fraction*100),
                       ("Tree (%)", low.tree_fraction*100, high.tree_fraction*100),
                       ("Grass (%)", low.grass_fraction*100, high.grass_fraction*100),
                       ("Shrub (%)", low.shrub_fraction*100, high.shrub_fraction*100),
                       ("Built (%)", low.built_fraction*100, high.built_fraction*100),
                       ("Water (%)", low.water_fraction*100, high.water_fraction*100),
                       ("Crops (%)", low.crops_fraction*100, high.crops_fraction*100),
                       ("Elevation (m)", low.elevation_mean_m, high.elevation_mean_m),
                       ("Water distance (m)", low.distance_to_water_m, high.distance_to_water_m),
                       ("Patch count", low.vegetation_patch_count, high.vegetation_patch_count),
                       ("Edge (m/ha)", low.vegetation_edge_density_m_per_ha, high.vegetation_edge_density_m_per_ha),
                       ("Low-confidence (%)", low.dw_low_confidence_fraction*100, high.dw_low_confidence_fraction*100)]
            axes[2].axis("off")
            tab = axes[2].table(cellText=[[name,f"{a:.1f}",f"{b:.1f}"] for name,a,b in entries],
                                colLabels=["Observed feature","Lower","Higher"], colWidths=[.55,.22,.23], loc="center")
            tab.auto_set_font_size(False)
            tab.set_fontsize(9)
            tab.scale(1, 1.55)
            fig.suptitle(f"Example {number}: strict matched pair, region {pair.fold}\n"
                         f"High minus low LST = {pair.temperature_difference_c:+.2f} C; separation = {pair.separation_m:.0f} m", fontsize=13)
            fig.legend(handles=[Patch(color=COLORS[c], label=CLASS_NAMES[c]) for c in sorted(present)],
                       loc="lower center", ncol=6, fontsize=9, bbox_to_anchor=(.5,.045))
            fig.text(.5,.01,"Example chosen by matching score before temperature inspection. Each map is a 300 x 300 m grid.",
                     ha="center", fontsize=10)
            fig.subplots_adjust(top=.78, bottom=.18, wspace=.3)
            fig.savefig(folder/f"pair_{number:02d}.png", dpi=160)
            plt.close(fig)
    pd.DataFrame(audit).to_csv(folder/"raster_hand_checks.csv", index=False)


def write_result_sheet(summary, regions, flow, config, output):
    """A reproducible plain-English result table, including small and empty groups."""
    lines = ["# Vegetation layout: matched-grid exploration", "",
             "Temperature difference = high-metric grid minus low-metric grid (C). Negative means the high-metric grid is cooler.", "",
             "This compares observed grids on one date. It does not isolate a single layout variable or estimate causal cooling.", "",
             "## All comparisons", "",
             "| Rules | Layout metric | Subset | Pairs | Mean difference C | Median difference C | Higher metric cooler |",
             "|---|---|---|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        mean = f"{row.mean_difference_c:+.3f}" if row.n_pairs else "NA"
        median = f"{row.median_difference_c:+.3f}" if row.n_pairs else "NA"
        lines.append(f"| {row.profile} | {LABELS[row.metric]} | {row.subset} | {row.n_pairs} | {mean} | {median} | {row.high_metric_cooler_pairs} / {row.n_pairs} |")
    lines += ["", "## What the comparison covers", "",
              "- Input: 629 development grids with mapped trees, grass or shrub. All 751 zero-vegetation grids remain in the original prediction dataset.",
              "- Strict: each land-cover fraction and total vegetation differ by at most 5 percentage points, elevation by 20 m, and mapped-water distance by 300 m.",
              "- Both grids must be in the same existing spatial region and within 2 km. Vegetation cover cannot differ by more than a factor of 1.5.",
              "- Relaxed: double the numeric calipers and geographic radius. This is less comparable, not extra independent evidence.",
              "- Require layout gaps of 25 percentage points in largest share, 3 patches, or 50 m/ha in edge density, respectively.",
              "- Match each metric separately. Sort by mean normalized control gap plus normalized geographic distance, then greedily choose pairs without replacement.",
              "- A grid can appear in different metric/profile comparisons. Within one comparison it appears only once.",
              "- The 10% vegetation sensitivity keeps only existing pairs whose two grids both reach 10%. It does not rematch.",
              "- Rules are practical choices fixed after inspecting predictor-only match availability, before calculating these paired temperature differences. Earlier development analyses had already viewed temperatures, so this is exploratory, not preregistered.",
              "- Examples are the first three strict largest-share pairs by matching score, chosen before attaching temperatures.", "",
              "## Limits", "",
              "Small matched samples, incomplete control balance, correlated layout metrics, uncertain land-cover labels and unmeasured conditions limit interpretation. Nearby pairs may remain spatially dependent. No p-values or confidence intervals are reported. All four spatial-region summaries, including empty regions, are in by_spatial_region.csv.",
              "", "The original prediction models and final holdout are not part of this comparison.", "",
              "## Files", "",
              "Read summary.csv and paired_temperature_differences.png first. pairs_before_temperature.csv documents selection; pair_results.csv attaches the observed temperatures. pair_covariates.csv reports every matching gap. matching_flow.csv includes unmatched counts. examples/ contains the chosen maps and raw label pixels.", "",
              "## Method reference", "",
              "Designing matches before outcome comparison and checking observed covariate balance follow general observational-study principles. This project's simple greedy comparison is not a causal-inference implementation: https://pmc.ncbi.nlm.nih.gov/articles/PMC2943670/", "",
              "AI disclosure: Codex drafted and ran this analysis, figures and checks. The student is reviewing its logic and examples.", ""]
    (output/"RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def create_matching_reports(features, pairs, covariates, summary, regions, flow, examples, config, output):
    temperature_comparison(pairs, config, output)
    matching_balance(covariates, config, output)
    coverage_support(features, pairs, config, output)
    example_maps(features, pairs, examples, output)
    balance = covariates.groupby(["profile", "metric", "feature"]).agg(
        n_pairs=("pair_id", "size"), mean_signed_gap=("difference_high_minus_low", "mean"),
        mean_gap_fraction_of_limit=("gap_fraction_of_limit", "mean"),
        max_gap_fraction_of_limit=("gap_fraction_of_limit", "max"))
    balance.to_csv(output/"balance_summary.csv")
    write_result_sheet(summary, regions, flow, config, output)
