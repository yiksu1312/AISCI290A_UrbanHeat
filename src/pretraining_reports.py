"""Development-only plots and small worksheets for explaining the data."""
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from .common import save_json
from .study_data import study_paths, fetch_boundary
from .features import FEATURES_B, TARGET, CLASS_NAMES, aligned_cell

COLORS = ["#419bdf", "#397d49", "#88b053", "#7a87c6", "#e49635",
          "#dfc35a", "#c4281b", "#a59b8f", "#b39fe1"]


def spatial_map(table, plan, report):
    """Plot only location/roles here: no holdout temperature visualization."""
    fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
    colors = {0:"#2166ac", 1:"#67a9cf", 2:"#a6dba0", 3:"#1b7837"}
    for fold, color in colors.items():
        rows = table[(table.role == "development") & (table.cv_fold == fold)]
        ax.scatter(rows.center_x/1000, rows.center_y/1000, c=color, marker="s", s=11)
    for role, color in [("holdout", "#b35806"), ("holdout_gap", "#cccccc")]:
        rows = table[table.role == role]
        ax.scatter(rows.center_x/1000, rows.center_y/1000, c=color, marker="s", s=11)
    bad = table[~table.quality_pass]
    ax.scatter(bad.center_x/1000, bad.center_y/1000, c="black", marker="x", s=8, linewidths=.5)
    city, _, _ = fetch_boundary(plan["settings"])
    polygons = list(city.geoms) if hasattr(city, "geoms") else [city]
    for polygon in polygons:
        xy = np.asarray(polygon.exterior.coords)/1000
        ax.plot(xy[:, 0], xy[:, 1], color="#444444", linewidth=.6)
    handles = [Patch(color=color, label=f"Development fold {fold}") for fold, color in colors.items()]
    handles += [Patch(color="#b35806", label="Holdout (eastern area)"),
                Patch(color="#cccccc", label="300 m holdout gap"),
                plt.Line2D([], [], marker="x", color="black", linestyle="", label="Fails quality rules")]
    ax.legend(handles=handles, fontsize=8, loc="upper left")
    ax.set(xlabel="UTM easting (km)", ylabel="UTM northing (km)",
           title="Irvine: location-only split, fixed before expanded temperature EDA")
    ax.set_aspect("equal")
    fig.savefig(report/"spatial_split.png", dpi=180)
    plt.close(fig)


def example_worksheets(development, report):
    """Pick three DEVELOPMENT examples by coverage/confidence, then show the arithmetic."""
    raw, _, _ = study_paths()
    vegetation = development[["tree_fraction", "grass_fraction", "shrub_fraction"]].sum(axis=1)
    choices = [("vegetation_rich", vegetation.idxmax()),
               ("low_confidence", development.dw_mean_top1_probability.idxmin()),
               ("built_rich", development.built_fraction.idxmax()),
               ("fragmented", development.vegetation_patch_count.idxmax())]
    folder = report/"examples"
    folder.mkdir(exist_ok=True)
    rows = []
    cmap = ListedColormap(COLORS)
    with rasterio.open(raw/"dynamic_world/label_10m.tif") as ds:
        for name, index in choices:
            row = development.loc[index]
            bounds = [row.easting_min, row.northing_min, row.easting_min+300, row.northing_min+300]
            labels = aligned_cell(ds, bounds, 10)
            veg = np.isin(labels, [1, 2, 5])
            components, count = ndimage.label(veg, structure=[[0,1,0],[1,1,1],[0,1,0]])
            patch_sizes = np.bincount(components.ravel())[1:]
            edges = np.count_nonzero(veg[:,1:] != veg[:,:-1]) + np.count_nonzero(veg[1:,:] != veg[:-1,:])
            rr, cc = np.indices(labels.shape)
            pd.DataFrame({"pixel_row":rr.ravel(), "pixel_col":cc.ravel(),
                          "label":labels.ravel(), "vegetation":veg.ravel(),
                          "patch_id":components.ravel()}).to_csv(folder/(name+"_pixels.csv"), index=False)
            calculation = {"example":name, "grid_id":row.grid_id, "pixels":900,
                "vegetation_pixels":int(veg.sum()), "patch_count":int(count),
                "largest_patch_pixels":int(patch_sizes.max()) if count else 0,
                "internal_boundary_sides":int(edges), "edge_length_m":int(edges*10),
                "edge_density_m_per_ha":float(edges*10/9),
                "largest_patch_vegetation_fraction":row.largest_patch_vegetation_fraction,
                "mean_top1_probability":row.dw_mean_top1_probability, "lst_mean_c":row[TARGET]}
            rows.append(calculation)
            fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained")
            axes[0].imshow(labels, cmap=cmap, norm=BoundaryNorm(np.arange(-.5,9),9), interpolation="nearest")
            axes[1].imshow(veg, cmap=ListedColormap(["#eeeeee","#397d49"]), vmin=0, vmax=1, interpolation="nearest")
            axes[2].imshow(np.ma.masked_where(components==0, components), cmap="tab20", interpolation="nearest")
            for ax, title in zip(axes, ["Predicted land-cover label", "Vegetation = trees + grass + shrub",
                                      f"4-neighbour patches: {count}"]):
                ax.set_title(title, fontsize=10)
                ax.set(xlabel="10 m pixel column", ylabel="10 m pixel row")
            fig.suptitle(f"{name}: {row.grid_id}\n"
                         f"{int(veg.sum())}/900 vegetation pixels; {edges} sides x 10 m / 9 ha = {edges*10/9:.2f} m/ha",
                         fontsize=11)
            present = np.unique(labels)
            fig.legend(handles=[Patch(color=COLORS[int(code)], label=CLASS_NAMES[int(code)]) for code in present],
                       loc="upper center", bbox_to_anchor=(.5, 0), ncol=4, fontsize=8)
            fig.savefig(folder/(name+".png"), dpi=160, bbox_inches="tight")
            plt.close(fig)
    pd.DataFrame(rows).to_csv(folder/"hand_check.csv", index=False)


def create_reports(table, development, flow, plan, report):
    spatial_map(table, plan, report)
    role_counts = table.groupby("role").quality_pass.agg(["size", "sum"]).rename(
        columns={"size":"before_quality", "sum":"after_quality"})
    role_counts["quality_removed"] = role_counts.before_quality-role_counts.after_quality
    role_counts.to_csv(report/"counts_by_role.csv")
    development[FEATURES_B+[TARGET]].describe().T.to_csv(report/"development_describe.csv")
    correlations = development[FEATURES_B+[TARGET]].corr()
    correlations.to_csv(report/"development_correlations.csv")
    vegetation = development[["tree_fraction","grass_fraction","shrub_fraction"]].sum(axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    axes[0].hist(development[TARGET], bins=24, color="#b35806", edgecolor="white")
    axes[0].set(xlabel="Land surface temperature (C)", ylabel="Development grids")
    axes[1].scatter(vegetation, development[TARGET], s=9, alpha=.45, color="#397d49")
    axes[1].set(xlabel="Tree + grass + shrub fraction", ylabel="LST (C)")
    axes[2].scatter(development.built_fraction, development[TARGET], s=9, alpha=.45, color="#a63603")
    axes[2].set(xlabel="Built fraction", ylabel="LST (C)")
    fig.suptitle("Development data only: associations, not causal effects")
    fig.savefig(report/"development_eda.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6), layout="constrained")
    for ax, name in zip(axes.ravel(), FEATURES_B):
        ax.hist(development[name], bins=20, color="#43849c", edgecolor="white")
        ax.set_title(name.replace("_","\n"), fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("Predictor distributions: development data only")
    fig.savefig(report/"predictor_distributions.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    heat = ax.imshow(correlations, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(correlations)), correlations.columns, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(correlations)), correlations.columns, fontsize=8)
    ax.set_title("Development Pearson correlations (exploratory, no feature selection)")
    fig.colorbar(heat, ax=ax, shrink=.7)
    fig.savefig(report/"development_correlations.png", dpi=160)
    plt.close(fig)
    example_worksheets(development, report)
    anomaly_traces(development, report)

    summary = {"development_rows":len(development),
        "development_lst_range_c":[float(development[TARGET].min()),float(development[TARGET].max())],
        "zero_vegetation_grids":int((vegetation == 0).sum()),
        "grids_with_negative_dem_pixels":int((development.dem_negative_pixel_count > 0).sum()),
        "mean_low_confidence_pixel_fraction":float(development.dw_low_confidence_fraction.mean()),
        "water_distance_capped_grids":int(development.water_distance_capped.sum()),
        "constant_predictors":[name for name in FEATURES_B if development[name].nunique() <= 1],
        "holdout_target_eda_performed":False,
        "interpretation":"Single-date mapped land cover and surface temperature; observational association only."}
    save_json(report/"summary.json", summary)
    return summary


def anomaly_traces(development, report):
    """Trace unusual DEVELOPMENT pixels; do not silently repair source values."""
    raw, _, _ = study_paths()
    rows = []
    with rasterio.open(raw/"srtm/elevation_30m.tif") as ds:
        for grid in development[development.dem_negative_pixel_count > 0].itertuples():
            bounds = [grid.easting_min, grid.northing_min, grid.easting_min+300, grid.northing_min+300]
            heights = aligned_cell(ds, bounds, 30).astype(float)
            for row, col in np.argwhere(heights < 0):
                rows.append({"grid_id":grid.grid_id, "pixel_row":int(row), "pixel_col":int(col),
                    "center_x":grid.easting_min+(col+.5)*30,
                    "center_y":grid.northing_min+300-(row+.5)*30,
                    "source_elevation_m":float(heights[row,col]),
                    "grid_mean_original_m":float(heights.mean()),
                    "grid_mean_excluding_negative_m":float(heights[heights>=0].mean()),
                    "action":"Retained original value; exclusion mean is diagnostic only."})
    pd.DataFrame(rows).to_csv(report/"negative_dem_pixel_trace.csv", index=False)
    low = development.loc[development.dw_mean_top1_probability.idxmin()]
    bounds = [low.easting_min,low.northing_min,low.easting_min+300,low.northing_min+300]
    with rasterio.open(raw/"dynamic_world/top1_probability_10m.tif") as ds:
        probability = aligned_cell(ds,bounds,10)
    rr,cc = np.indices(probability.shape)
    pd.DataFrame({"pixel_row":rr.ravel(),"pixel_col":cc.ravel(),
                  "top1_probability":probability.ravel()}).to_csv(
                      report/"examples/low_confidence_probabilities.csv",index=False)
    fig,ax = plt.subplots(figsize=(6,5),layout="constrained")
    plot = ax.imshow(probability,vmin=0,vmax=1,cmap="viridis",interpolation="nearest")
    fig.colorbar(plot,ax=ax,label="Top-1 predicted probability")
    ax.set(title=f"Low-confidence development example\n{low.grid_id}",
           xlabel="10 m pixel column",ylabel="10 m pixel row")
    fig.savefig(report/"examples/low_confidence_probability.png",dpi=160)
    plt.close(fig)


