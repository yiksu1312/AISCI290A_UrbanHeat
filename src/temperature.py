"""Area-weighted grid temperatures from original Landsat DN/QA pixels."""
import json
import math
from contextlib import ExitStack
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds

from .common import ROOT, RAW, PROCESSED, REPORTS, geometry, landsat_valid, save_json, sha256

EXAMPLE_GRIDS = [
    ("A", "water", "utm11n_425400_3726000_300"),
    ("B", "grass", "utm11n_428100_3726600_300"),
    ("C", "built", "utm11n_423000_3725700_300"),
]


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


def _write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    frame.to_csv(tmp,index=False,float_format="%.12f")
    tmp.replace(path)


def _check_with_equal_area_pieces(datasets, frame, size):
    """Independent check for this scene's 30 m pixels / 15 m boundary offset.

    Split each source pixel into four equal bookkeeping pieces, without creating
    a new raster product or claiming finer temperature observations.
    """
    ds=datasets[0]
    t=ds.transform
    step=15.0
    if not (t.a==30 and t.e==-30 and t.b==t.d==0 and
            np.isclose(t.c/step,round(t.c/step)) and np.isclose(t.f/step,round(t.f/step))):
        raise ValueError("The independent 15 m area-piece check requires this scene's grid geometry.")
    dn,qa,rad=[d.read(1) for d in datasets]
    temp=np.repeat(np.repeat(dn.astype(float)*.00341802+149-273.15,2,axis=0),2,axis=1)
    valid=np.repeat(np.repeat(landsat_valid(dn,qa,rad),2,axis=0),2,axis=1)
    errors=[]
    for row in frame.itertuples():
        r0=(t.f-row.northing_min-size)/step
        c0=(row.easting_min-t.c)/step
        n=size/step
        if not all(np.isclose(x,round(x),atol=1e-8,rtol=0) for x in [r0,c0,n]):
            raise ValueError("Grid does not align with the area-check pieces.")
        r0,c0,n=int(round(r0)),int(round(c0)),int(round(n))
        a=temp[r0:r0+n,c0:c0+n]
        v=valid[r0:r0+n,c0:c0+n]
        expected=float(a[v].mean()) if v.any() else float("nan")
        np.testing.assert_allclose(row.lst_mean_c,expected,atol=1e-10,rtol=0,equal_nan=True)
        np.testing.assert_allclose(row.lst_valid_area_fraction,float(v.mean()),atol=1e-12,rtol=0)
        if np.isfinite(expected):
            errors.append(abs(row.lst_mean_c-expected))
    return {"method":"Independent 15 m equal-area bookkeeping pieces; no new temperature raster",
            "grid_count":len(frame),"maximum_mean_error_c":max(errors,default=0.0),"passed":True}


def _plots(folder, detail_a, comparison, geo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.colors import TwoSlopeNorm

    west,south=425400,3726000
    colors={900:"#3977ad",450:"#8dbbd9",225:"#d0e2ef"}
    fig,ax=plt.subplots(figsize=(8,8),layout="constrained")
    for row in detail_a.itertuples():
        x0,x1=max(row.center_x-15,west)-west,min(row.center_x+15,west+300)-west
        y0,y1=max(row.center_y-15,south)-south,min(row.center_y+15,south+300)-south
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor=colors[int(row.overlap_area_m2)],
                               edgecolor="white",linewidth=.7))
    for pos in np.arange(-15,316,30):
        ax.plot([pos,pos],[-15,315],color="#999999",linewidth=.4,zorder=0)
        ax.plot([-15,315],[pos,pos],color="#999999",linewidth=.4,zorder=0)
    ax.add_patch(Rectangle((0,0),300,300,fill=False,edgecolor="#151515",linewidth=2))
    ax.text(150,150,"81 full overlaps\n900 m2 each",ha="center",va="center",color="white",fontsize=13)
    ax.set(xlim=(-25,325),ylim=(-25,325),aspect="equal",
           xlabel="East from 300 m grid edge (m)",ylabel="North from 300 m grid edge (m)")
    ax.set_title("Original 30 m pixels / 300 m grid\n15 m offset in both directions",fontsize=14)
    handles=[Patch(facecolor=colors[a],label=label) for a,label in [
        (900,"81 interior: 30 x 30 = 900 m2"),
        (450,"36 edge: 15 x 30 = 450 m2"),
        (225,"4 corner: 15 x 15 = 225 m2")]]
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.10),frameon=False)
    fig.savefig(folder/"overlap_areas.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
    if comparison is not None:
        fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
        delta=comparison.new_minus_old_c
        axes[0].hist(delta,bins=24,color="#3977ad",edgecolor="white")
        axes[0].axvline(0,color="#222222",linewidth=1)
        axes[0].set(xlabel="Area-weighted minus aligned mean (C)",ylabel="Grid count",
                    title="Change across all 380 grids")
        west,south,east,north=geo["pilot_bounds"]
        width=int((east-west)/geo["grid_size_m"])
        values=delta.to_numpy().reshape(-1,width)
        span=max(float(abs(delta).max()),.01)
        artist=axes[1].imshow(values,origin="lower",extent=[west,east,south,north],interpolation="nearest",
                              cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-span,vcenter=0,vmax=span))
        axes[1].set(xlabel="UTM 11N easting (m)",ylabel="UTM 11N northing (m)",title="Where means changed")
        axes[1].ticklabel_format(style="plain",useOffset=False)
        axes[1].tick_params(axis="x",rotation=30,labelsize=8)
        fig.colorbar(artist,ax=axes[1],label="New minus old (C)")
        fig.savefig(folder/"temperature_change.png",dpi=160,bbox_inches="tight")
        plt.close(fig)


def aggregate_temperature(config):
    geo=geometry(config)
    manifest_path=RAW/"landsat/selected_scene.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["geometry"]!=geo:
        raise ValueError("Current geometry differs from the downloaded Landsat selection.")
    source_folder=RAW/"landsat"/manifest["stac_id"]
    paths=[source_folder/(b+".tif") for b in ["ST_B10","QA_PIXEL","QA_RADSAT"]]
    records={f["path"]:f for f in manifest["files"]}
    inputs=[]
    for path in paths:
        relative=path.relative_to(ROOT).as_posix()
        actual=sha256(path)
        if records[relative]["sha256"]!=actual:
            raise ValueError("Native Landsat integrity check failed: "+relative)
        inputs.append({"path":relative,"sha256":actual})
    folder=REPORTS/"temperature_area_weighted"
    folder.mkdir(parents=True,exist_ok=True)
    example_ids={grid_id:letter for letter,_,grid_id in EXAMPLE_GRIDS}
    threshold=float(config["min_pilot_valid_fraction"])
    size=geo["grid_size_m"]
    west,south,east,north=geo["pilot_bounds"]
    rows,examples,details={}, {}, {}
    ordered=[]
    with ExitStack() as stack:
        datasets=[stack.enter_context(rasterio.open(p)) for p in paths]
        for bottom in range(int(south),int(north),size):
            for left in range(int(west),int(east),size):
                grid_id=f"utm11n_{left}_{bottom}_{size}"
                stats,detail=native_cell(datasets,[left,bottom,left+size,bottom+size],geo["crs"])
                row={"grid_id":grid_id,"easting_min":left,"northing_min":bottom,**stats,
                     "lst_coverage_eligible":bool(stats["lst_valid_area_fraction"]>=threshold and np.isfinite(stats["lst_mean_c"]))}
                ordered.append(row)
                if grid_id in example_ids:
                    letter=example_ids[grid_id]
                    examples[letter]=row
                    details[letter]=detail
        frame=pd.DataFrame(ordered)
        assert frame.grid_id.is_unique
        # Adjacent grids must partition the native source contributions, even when a
        # single source pixel straddles two or four grids.
        whole,_=native_cell(datasets,geo["pilot_bounds"],geo["crs"])
        for field in ["grid_area_m2","lst_valid_area_m2","lst_invalid_area_m2"]:
            np.testing.assert_allclose(frame[field].sum(),whole[field],atol=1e-6,rtol=0)
        np.testing.assert_allclose(frame.lst_weighted_numerator_c_m2.sum(),
                                   whole["lst_weighted_numerator_c_m2"],atol=1e-5,rtol=0)
        independent=_check_with_equal_area_pieces(datasets,frame,size)
        native_transform=list(datasets[0].transform)[:6]
    comparison=None
    audit=PROCESSED/"pilot_grid_audit.csv"
    if audit.exists():
        old=pd.read_csv(audit)
        if not old.grid_id.is_unique or set(old.grid_id)!=set(frame.grid_id):
            raise ValueError("Old audit and new weighted table have different grid IDs.")
        comparison=frame[["grid_id","easting_min","northing_min","lst_mean_c","lst_valid_area_fraction"]].rename(
            columns={"lst_mean_c":"area_weighted_mean_c","lst_valid_area_fraction":"area_weighted_valid_fraction"}).merge(
                old[["grid_id","lst_mean_c","lst_valid_fraction"]].rename(
                    columns={"lst_mean_c":"aligned_mean_c","lst_valid_fraction":"aligned_valid_fraction"}),
                on="grid_id",validate="one_to_one",sort=False)
        comparison["new_minus_old_c"]=comparison.area_weighted_mean_c-comparison.aligned_mean_c
        _write_csv(comparison,folder/"comparison.csv")
    target=PROCESSED/"pilot_grid_temperature.csv"
    _write_csv(frame,target)
    for letter,detail in details.items():
        _write_csv(detail,folder/(letter+"_pixel_contributions.csv"))
        if examples[letter]["lst_valid_area_m2"]:
            np.testing.assert_allclose(detail.normalized_valid_area_weight.sum(),1,atol=1e-12)
    _plots(folder,details["A"],comparison,geo)
    delta=comparison.new_minus_old_c if comparison is not None else None
    report={"computed_at_utc":datetime.now(timezone.utc).isoformat(),
            "source_scene":manifest["stac_id"],"source_datetime":manifest["datetime"],
            "geometry":geo,"native_transform":native_transform,"inputs":inputs,
            "implementation_sha256":sha256(__file__),
            "target_table":{"path":target.relative_to(ROOT).as_posix(),"sha256":sha256(target),
                            "temperature_column":"lst_mean_c","coverage_column":"lst_valid_area_fraction"},
            "grid_count":len(frame),"coverage_threshold":threshold,
            "coverage_eligible_grids":int(frame.lst_coverage_eligible.sum()),
            "grids_with_incomplete_valid_area":int((frame.lst_valid_area_fraction<1).sum()),
            "minimum_valid_area_fraction":float(frame.lst_valid_area_fraction.min()),
            "total_grid_area_m2":float(frame.grid_area_m2.sum()),
            "total_valid_area_m2":float(frame.lst_valid_area_m2.sum()),
            "total_invalid_area_m2":float(frame.lst_invalid_area_m2.sum()),
            "independent_check":independent,"study_area_partition_check_passed":True,
            "temperature_formula":"DN * 0.00341802 + 149 - 273.15 (float64)",
            "qa_rule":"DN > 0; QA_PIXEL bits 0..5 clear; QA_RADSAT == 0; water retained",
            "mean_formula":"sum(temperature_c * valid_overlap_area_m2) / sum(valid_overlap_area_m2)",
            "zero_valid_area_rule":"Blank/NaN mean; coverage 0; ineligible; never replace with zero temperature",
            "examples":examples,
            "comparison":None if delta is None else {
                "old_table_sha256":sha256(audit),"difference_definition":"new weighted minus old aligned",
                "mean_difference_c":float(delta.mean()),"mean_absolute_difference_c":float(abs(delta).mean()),
                "maximum_absolute_difference_c":float(abs(delta).max()),
                "minimum_difference_c":float(delta.min()),"maximum_difference_c":float(delta.max()),
                "grids_abs_change_over_0_1_c":int((abs(delta)>.1).sum()),
                "grids_abs_change_over_0_5_c":int((abs(delta)>.5).sum())},
            "notes":["Areas are calculated in the shared UTM metre grid.",
                     "Treating each delivered source pixel as constant makes the rectangle overlap calculation exact for that raster representation.",
                     "The old audit and aligned raster are retained for comparison. Use this new table for grid temperature targets.",
                     "Area weighting does not remove retrieval uncertainty, mixed pixels or thermal spatial correlation.",
                     "This pilot temperature table is not a complete feature/training dataset."]}
    save_json(folder/"summary.json",report)
    print(json.dumps({key:report[key] for key in ["target_table","grid_count","coverage_eligible_grids",
          "grids_with_incomplete_valid_area","minimum_valid_area_fraction","total_invalid_area_m2",
          "independent_check","comparison"]},indent=2))
    return report
