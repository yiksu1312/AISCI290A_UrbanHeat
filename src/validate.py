"""Inspect real files, alignment and a 300 m grid audit; never fabricate missing data."""
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.windows import from_bounds

from .common import ROOT, RAW, PROCESSED, REPORTS, geometry, raster_grid, save_json, sha256

LAYERS = {
    "landsat": ("data/processed/landsat_temperature_c_30m.tif", 30),
    "dynamic_world": ("data/raw/dynamic_world/label_10m.tif", 10),
    "srtm": ("data/raw/srtm/elevation_30m.tif", 30)
}
LABELS = ["water","trees","grass","flooded_vegetation","crops","shrub_and_scrub","built","bare","snow_and_ice"]
COLORS = ["#419bdf","#397d49","#88b053","#7a87c6","#e49635","#dfc35a","#c4281b","#a59b8f","#b39fe1"]

def tile(dataset, bounds):
    window = from_bounds(*bounds, transform=dataset.transform).round_offsets().round_lengths()
    return dataset.read(1, window=window, masked=True)

def validate(config):
    REPORTS.mkdir(parents=True, exist_ok=True)
    geo = geometry(config)
    results = {}
    datasets = {}
    # Check every downloaded file against its acquisition manifest.
    for manifest in [RAW/"landsat/selected_scene.json",RAW/"dynamic_world/selected_scene.json",RAW/"srtm/manifest.json"]:
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for f in data["files"]:
                if not (ROOT/f["path"]).exists() or sha256(ROOT/f["path"]) != f["sha256"]:
                    raise RuntimeError("File integrity check failed: "+f["path"])
    for name, (relative, resolution) in LAYERS.items():
        path = ROOT/relative
        if not path.exists():
            results[name] = {"status": "not_downloaded"}
            continue
        ds = rasterio.open(path)
        datasets[name] = ds
        expected, width, height = raster_grid(geo["context_bounds"], resolution)
        if ds.crs != rasterio.crs.CRS.from_string(geo["crs"]) or not ds.transform.almost_equals(expected):
            raise RuntimeError(name+": CRS or origin does not match the common grid.")
        if ds.width != width or ds.height != height:
            raise RuntimeError(name+": unexpected raster dimensions.")
        arr = tile(ds, geo["pilot_bounds"])
        values = arr.compressed()
        if not len(values):
            raise RuntimeError(name+": no valid pilot pixels.")
        if name == "dynamic_world" and not np.isin(values, np.arange(9)).all():
            raise RuntimeError("Dynamic World labels outside 0..8.")
        results[name] = {"status": "verified", "path": relative, "shape": [ds.height,ds.width],
                         "resolution_m": resolution, "valid_pilot_pixels": len(values),
                         "total_pilot_pixels": arr.size, "valid_pilot_fraction": len(values)/arr.size,
                         "min": float(values.min()), "max": float(values.max()),
                         "mean": float(values.mean()) if name != "dynamic_world" else None}
    try:
        rows, features = [], []
        west,south,east,north = geo["pilot_bounds"]
        size = geo["grid_size_m"]
        converter = Transformer.from_crs(geo["crs"],"EPSG:4326",always_xy=True)
        for bottom in range(int(south),int(north),size):
            for left in range(int(west),int(east),size):
                bounds = [left,bottom,left+size,bottom+size]
                grid_id = f"utm11n_{left}_{bottom}_{size}"
                row = {"grid_id":grid_id,"easting_min":left,"northing_min":bottom,"area_m2":size*size}
                if "landsat" in datasets:
                    a=tile(datasets["landsat"],bounds)
                    row["lst_valid_fraction"]=a.count()/a.size
                    row["lst_mean_c"]=float(a.mean()) if a.count() else None
                if "dynamic_world" in datasets:
                    a=tile(datasets["dynamic_world"],bounds)
                    v=a.compressed()
                    row["dw_valid_fraction"]=len(v)/a.size
                    for code,label in enumerate(LABELS):
                        row[label+"_fraction_of_valid"]=float((v==code).mean()) if len(v) else None
                if "srtm" in datasets:
                    a=tile(datasets["srtm"],bounds)
                    row["elevation_valid_fraction"]=a.count()/a.size
                    row["elevation_mean_m"]=float(a.mean()) if a.count() else None
                row["coverage_eligible"]=bool(
                    row.get("lst_valid_fraction",0)>=config["min_pilot_valid_fraction"] and
                    row.get("dw_valid_fraction",0)>=config["dynamic_world_min_valid_fraction"])
                rows.append(row)
                ring=[converter.transform(x,y) for x,y in
                      [(left,bottom),(left+size,bottom),(left+size,bottom+size),(left,bottom+size),(left,bottom)]]
                features.append({"type":"Feature","properties":{"grid_id":grid_id},
                                 "geometry":{"type":"Polygon","coordinates":[ring]}})
        frame = pd.DataFrame(rows)
        if not frame.grid_id.is_unique:
            raise RuntimeError("Duplicate grid IDs.")
        PROCESSED.mkdir(parents=True,exist_ok=True)
        frame.to_csv(PROCESSED/"pilot_grid_audit.csv",index=False)
        save_json(PROCESSED/"pilot_grid.geojson",{"type":"FeatureCollection","features":features})
        if datasets:
            fig, axes = plt.subplots(1,len(datasets),figsize=(5*len(datasets),5),squeeze=False)
            for ax,(name,ds) in zip(axes[0],datasets.items()):
                a=tile(ds,geo["pilot_bounds"])
                if name=="dynamic_world":
                    artist=ax.imshow(a,extent=[west,east,south,north],cmap=ListedColormap(COLORS),
                                     norm=BoundaryNorm(np.arange(-0.5,9.5),9))
                    bar=fig.colorbar(artist,ax=ax,ticks=np.arange(9),fraction=0.046,pad=0.04)
                    bar.ax.set_yticklabels(LABELS,fontsize=7)
                else:
                    artist=ax.imshow(a,extent=[west,east,south,north],
                                     cmap="inferno" if name=="landsat" else "terrain")
                    fig.colorbar(artist,ax=ax,label="Surface temperature (deg C)" if name=="landsat" else "Elevation (m)",
                                 fraction=0.046,pad=0.04)
                ax.set_title(name.replace("_"," ").title())
                ax.set_xlabel("UTM 11N easting (m)")
                ax.set_ylabel("UTM 11N northing (m)")
                ax.ticklabel_format(style="plain",useOffset=False)
                ax.tick_params(axis="x",rotation=35,labelsize=8)
            fig.tight_layout()
            fig.savefig(REPORTS/"pilot_data_preview.png",dpi=170)
            plt.close(fig)
        report = {"checked_at_utc":datetime.now(timezone.utc).isoformat(),"geometry":geo,
                  "datasets":results,"grid_count":len(rows),"coverage_eligible_grids":int(frame.coverage_eligible.sum()),
                  "all_three_datasets_ready":all(x["status"]=="verified" for x in results.values()),
                  "notes":["This is a data audit, not a model evaluation or final training table.",
                           "Class fractions use valid classified area; missing data are separate.",
                           "Grid temperature audit uses the aligned 30 m raster with equal-area pixels.",
                           "Keep native Landsat crops for later exact boundary/area-weighting checks.",
                           "The pilot rectangle is not an official Irvine municipal boundary."],
                  "python":sys.version,"packages":{p:version(p) for p in
                     ["earthengine-api","rasterio","pyproj","numpy","pandas","matplotlib"]}}
        save_json(REPORTS/"data_validation.json",report)
        print(json.dumps(report,indent=2))
        return report
    finally:
        for ds in datasets.values():
            ds.close()
