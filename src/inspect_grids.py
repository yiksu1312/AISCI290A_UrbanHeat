"""Reproducible inspection of three 300 m cells; no feature/model changes."""
import json
import math
from contextlib import ExitStack
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.windows import Window, from_bounds

from .common import ROOT, RAW, PROCESSED, REPORTS, geometry, sha256, save_json
from .validate import LABELS, COLORS
from .temperature import overlap_weights, native_cell, EXAMPLE_GRIDS as EXAMPLES

def read_tile(ds, bounds):
    w = from_bounds(*bounds, transform=ds.transform).round_offsets().round_lengths()
    return ds.read(1, window=w, masked=True)


def rgb_tile(datasets, bounds):
    bands = [read_tile(ds, bounds) for ds in datasets]
    valid = np.logical_and.reduce([~np.ma.getmaskarray(b) for b in bands])
    rgb = np.stack([b.filled(0) for b in bands], axis=-1).astype(float)
    # Same fixed display settings for all grids; raw DN values remain unchanged.
    rgb = np.clip(rgb / 3000, 0, 1) ** (1 / 1.2)
    rgb[~valid] = 1
    return rgb, float(valid.mean())


def native_mean(datasets, bounds):
    stats, _ = native_cell(datasets, bounds)
    return {
        "native_area_weighted_mean_c": stats["lst_mean_c"],
        "native_valid_area_fraction": stats["lst_valid_area_fraction"],
        "native_intersecting_pixels": stats["native_valid_intersecting_pixels"],
    }


def draw_panels(axes, rgb, lst, labels, item, vmin, vmax):
    ax_rgb, ax_lst, ax_label = axes
    for ax in axes:
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 300)
        ax.set_xticks([0, 100, 200, 300])
        ax.set_yticks([0, 100, 200, 300])
        ax.set_xlabel("East from grid edge (m)")
        ax.set_aspect("equal")
    ax_rgb.set_ylabel("North from grid edge (m)")
    ax_rgb.imshow(rgb, extent=[0,300,0,300], origin="upper", interpolation="nearest")
    ax_rgb.set_title("Sentinel-2 RGB | 2025-06-16\n10 m; visual reference")
    heat = ax_lst.imshow(lst, extent=[0,300,0,300], origin="upper", interpolation="nearest",
                         cmap="inferno", vmin=vmin, vmax=vmax)
    ax_lst.set_title(f"Landsat LST | 2025-06-15\nMean {item['lst_mean_c']:.2f} C | valid {item['lst_valid_pixels']}/100")
    cmap=ListedColormap(COLORS)
    cmap.set_bad("#eeeeee")
    ax_label.imshow(labels, extent=[0,300,0,300], origin="upper", interpolation="nearest",
                    cmap=cmap, norm=BoundaryNorm(np.arange(-0.5,9.5),9))
    ax_label.set_title(f"Dynamic World | 2025-06-16\n30 x 30 labels | valid {item['dw_valid_pixels']}/900")
    # Pixel boundaries show the delivered spacings without upsampling the measurements.
    for ax, spacing in [(ax_lst,30),(ax_label,10)]:
        ax.set_xticks(np.arange(0,301,spacing),minor=True)
        ax.set_yticks(np.arange(0,301,spacing),minor=True)
        ax.grid(which="minor",color="white",alpha=.22,linewidth=.35)
        ax.tick_params(which="minor",bottom=False,left=False)
    legend=[Patch(facecolor=COLORS[i],label=f"{LABELS[i]}: {n}/900 ({n/item['dw_valid_pixels']*100:.2f}%)")
            for i,n in enumerate(item["class_counts"]) if n]
    ax_label.legend(handles=legend, loc="upper center",bbox_to_anchor=(.5,-.21),
                    frameon=False,fontsize=9,ncol=1)
    return heat


def inspect_grids(config):
    output=REPORTS/"grid_inspection"
    output.mkdir(parents=True,exist_ok=True)
    geo=geometry(config)
    source_manifests=[RAW/"landsat/selected_scene.json",RAW/"dynamic_world/selected_scene.json",
                      RAW/"reference_sentinel2/manifest.json"]
    inputs=[]
    for p in source_manifests:
        doc=json.loads(p.read_text(encoding="utf-8"))
        if "geometry" in doc and doc["geometry"] != geo:
            raise ValueError("Inspection source geometry differs from configuration.")
        for f in doc["files"]:
            if sha256(ROOT/f["path"]) != f["sha256"]:
                raise ValueError("Input integrity failure: "+f["path"])
        inputs.append({"manifest":p.relative_to(ROOT).as_posix(),"sha256":sha256(p)})
    landsat=json.loads(source_manifests[0].read_text(encoding="utf-8"))
    dw=json.loads(source_manifests[1].read_text(encoding="utf-8"))
    rgb_manifest=json.loads(source_manifests[2].read_text(encoding="utf-8"))
    if dw["source_properties"]["system:time_start"] != rgb_manifest["properties"]["system:time_start"]:
        raise ValueError("RGB reference does not match the Dynamic World acquisition.")
    frame=pd.read_csv(PROCESSED/"pilot_grid_audit.csv").set_index("grid_id")
    rows,images=[],[]
    converter=Transformer.from_crs(geo["crs"],"EPSG:4326",always_xy=True)
    with ExitStack() as stack:
        open_raster=lambda p:stack.enter_context(rasterio.open(p))
        temperature=open_raster(PROCESSED/"landsat_temperature_c_30m.tif")
        label_ds=open_raster(RAW/"dynamic_world/label_10m.tif")
        probability=open_raster(RAW/"dynamic_world/top1_probability_10m.tif")
        rgb_ds=[open_raster(RAW/"reference_sentinel2"/(b+"_10m.tif")) for b in ["B4","B3","B2"]]
        native=[open_raster(RAW/"landsat"/landsat["stac_id"]/(b+".tif")) for b in ["ST_B10","QA_PIXEL","QA_RADSAT"]]
        if native[0].crs != temperature.crs:
            raise ValueError("Native temperature and grid must share the projected CRS.")
        for ds in [label_ds,probability]+rgb_ds:
            if ds.crs != temperature.crs or ds.bounds != temperature.bounds:
                raise ValueError("Inspection inputs do not share projected bounds and CRS.")
        for ds in [probability]+rgb_ds:
            if ds.transform != label_ds.transform:
                raise ValueError("10 m inputs do not share the same origin.")
        for letter,name,grid_id in EXAMPLES:
            row=frame.loc[grid_id]
            west,south=int(row.easting_min),int(row.northing_min)
            bounds=[west,south,west+300,south+300]
            lst,labels,prob=[read_tile(d,bounds) for d in [temperature,label_ds,probability]]
            if lst.shape != (10,10) or labels.shape != (30,30):
                raise ValueError("Expected 100 temperature and 900 classified sample positions.")
            counts=np.bincount(labels.compressed(),minlength=9)
            mean=float(lst.astype(float).mean())
            np.testing.assert_allclose(mean,float(row.lst_mean_c),atol=1e-5,rtol=0)
            for i,label in enumerate(LABELS):
                np.testing.assert_allclose(counts[i]/labels.count(),row[label+"_fraction_of_valid"],atol=1e-12)
            rgb,rgb_fraction=rgb_tile(rgb_ds,bounds)
            lon,lat=converter.transform(west+150,south+150)
            native_stats=native_mean(native,bounds)
            item={"example":letter,"name":name,"grid_id":grid_id,"bounds_utm":bounds,
                  "center_longitude":lon,"center_latitude":lat,"area_m2":90000,
                  "lst_valid_pixels":int(lst.count()),"lst_total_pixels":int(lst.size),
                  "lst_mean_c":mean,"lst_sum_c":float(lst.astype(float).sum()),
                  "lst_min_c":float(lst.min()),"lst_max_c":float(lst.max()),
                  "dw_valid_pixels":int(labels.count()),"dw_total_pixels":int(labels.size),
                  "class_counts":counts.tolist(),"class_fractions":(counts/labels.count()).tolist(),
                  "top1_probability_mean":float(prob.mean()),
                  "top1_probability_below_0_6_fraction":float((prob.compressed()<.6).mean()),
                  "rgb_valid_fraction":rgb_fraction,**native_stats}
            item["aligned_minus_native_mean_c"]=mean-item["native_area_weighted_mean_c"]
            rows.append(item)
            images.append((rgb,lst,labels))
            pd.DataFrame(lst.filled(np.nan)).to_csv(output/(letter+"_temperature_10x10.csv"),index=False,header=False)
            pd.DataFrame(labels.filled(255)).to_csv(output/(letter+"_labels_30x30.csv"),index=False,header=False)
        # A common temperature scale makes comparisons visually honest.
        vmin=math.floor(min(float(x[1].min()) for x in images))
        vmax=math.ceil(max(float(x[1].max()) for x in images))
        fig,axes=plt.subplots(3,3,figsize=(13.5,14.5),layout="constrained")
        for i,(item,arrays) in enumerate(zip(rows,images)):
            draw_panels(axes[i],*arrays,item,vmin,vmax)
            axes[i,0].text(0,1.26,f"{item['example']} | {item['name'].upper()} | {item['grid_id']}",
                           transform=axes[i,0].transAxes,fontsize=10,fontweight="bold")
        fig.suptitle("300 m grid inspection | North is up | Same bounds across each row",fontsize=15)
        fig.savefig(output/"three_grids.png",dpi=170,bbox_inches="tight")
        plt.close(fig)
        for item,arrays in zip(rows,images):
            fig=plt.figure(figsize=(15,6.7))
            axes=[fig.add_axes([left,.26,.26,.56]) for left in [.055,.365,.695]]
            heat=draw_panels(axes,*arrays,item,vmin,vmax)
            color_ax=fig.add_axes([.635,.29,.012,.50])
            fig.colorbar(heat,cax=color_ax)
            color_ax.set_title("C",fontsize=11,pad=8)
            fig.suptitle(f"Grid {item['example']} ({item['name']}) | {item['grid_id']} | 300 m x 300 m",fontsize=13)
            fig.savefig(output/(item["example"]+"_"+item["name"]+".png"),dpi=160,bbox_inches="tight")
            plt.close(fig)
        pilot_rgb,_=rgb_tile(rgb_ds,geo["pilot_bounds"])
        fig,ax=plt.subplots(figsize=(8,8),layout="constrained")
        west,south,east,north=geo["pilot_bounds"]
        ax.imshow(pilot_rgb,extent=[west,east,south,north],origin="upper",interpolation="nearest")
        for item in rows:
            x,y,_,_=item["bounds_utm"]
            ax.add_patch(Rectangle((x,y),300,300,fill=False,color="#ffe658",linewidth=2))
            ax.annotate(item["example"],(x+150,y+150),xytext=(15,16),textcoords="offset points",
                        fontsize=16,color="black",weight="bold",bbox={"facecolor":"#ffe658","edgecolor":"none","pad":3})
        ax.set_title("Three 300 m examples within the Irvine pilot\nSentinel-2 RGB, 2025-06-16")
        ax.set_xlabel("UTM 11N easting (m)");ax.set_ylabel("UTM 11N northing (m)")
        ax.ticklabel_format(style="plain",useOffset=False);ax.tick_params(axis="x",rotation=30)
        fig.savefig(output/"locations.png",dpi=160);plt.close(fig)
    result={"generated_at_utc":datetime.now(timezone.utc).isoformat(),"geometry":geo,
            "inputs":inputs,"examples":rows,"checks":"Pixel dimensions, CSV means, class fractions, source hashes and reference timestamp passed.",
            "rgb_display":{"bands":["B4","B3","B2"],"DN_min":0,"DN_max":3000,"gamma":1.2},
            "temperature_display_range_c":[vmin,vmax],
            "notes":["Each temperature pixel is a delivered 30 m sample, not an independent 30 m thermal measurement.",
                     "The RGB image supports visual inspection and shares the underlying acquisition with Dynamic World; it is not independent ground truth.",
                     "Native-area means diagnose the 15 m Landsat grid offset. The audit CSV is not overwritten.",
                     "Examples selected by class fractions do not establish a vegetation cooling effect."]}
    save_json(output/"inspection.json",result)
    flat=[]
    for r in rows:
        flat.append({k:v for k,v in r.items() if not isinstance(v,list)})
    pd.DataFrame(flat).to_csv(output/"summary.csv",index=False)
    print(json.dumps({"output":str(output),"examples":[{k:r[k] for k in [
        "example","grid_id","lst_mean_c","native_area_weighted_mean_c","aligned_minus_native_mean_c",
        "lst_valid_pixels","dw_valid_pixels","class_counts","top1_probability_mean"]} for r in rows]},indent=2))
    return result
