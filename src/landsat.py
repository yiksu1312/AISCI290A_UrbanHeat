"""Download genuine USGS C2 L2 data from Microsoft's public mirror."""
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import Window, from_bounds
import requests

from .common import (ROOT, RAW, PROCESSED, REPORTS, geometry, raster_grid,
                     save_json, sha256, signature, write_raster, landsat_valid, temperature_c)

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"

def json_request(method, url, **kwargs):
    response = requests.request(method, url, timeout=90, **kwargs)
    response.raise_for_status()
    return response.json()

def read_asset(asset, bounds, crs):
    # Signed URLs are transient and never written to the manifest.
    signed = json_request("GET", SIGN, params={"href": asset["href"]})["href"]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="90",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF"):
        with rasterio.open(signed) as source:
            b = transform_bounds(crs, source.crs, *bounds)
            w = from_bounds(*b, transform=source.transform)
            left, top = math.floor(w.col_off), math.floor(w.row_off)
            right, bottom = math.ceil(w.col_off+w.width), math.ceil(w.row_off+w.height)
            window = Window(left, top, right-left, bottom-top)
            arr = source.read(1, window=window, boundless=True, fill_value=0)
            return arr, source.window_transform(window), source.crs, source.nodata

def prepare_temperature(config, native, valid, scene_id):
    geo = geometry(config)
    target_transform, width, height = raster_grid(geo["context_bounds"], 30)
    source = np.where(valid, temperature_c(native["ST_B10"][0]), -9999).astype("float32")
    destination = np.full((height, width), -9999, dtype="float32")
    reproject(source, destination, src_transform=native["ST_B10"][1],
              src_crs=native["ST_B10"][2], src_nodata=-9999,
              dst_transform=target_transform, dst_crs=geo["crs"], dst_nodata=-9999,
              resampling=Resampling.nearest)
    out = PROCESSED / "landsat_temperature_c_30m.tif"
    write_raster(out, destination, target_transform, geo["crs"], -9999,
                 "land_surface_temperature_c", units="degC", source_scene=scene_id,
                 resampling="nearest", note="Thermal information is not independent at 30 m.")
    return out

def download(config):
    manifest_path = RAW / "landsat/selected_scene.json"
    if manifest_path.exists():
        import json
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["config_signature"] != signature(config):
            raise RuntimeError("Config changed after download. Review the existing selection before replacing data.")
        for record in previous["files"]:
            path = ROOT / record["path"]
            if not path.exists() or sha256(path) != record["sha256"]:
                raise RuntimeError("Existing Landsat file missing or changed: " + record["path"])
        print("Verified existing Landsat download:", previous["stac_id"], flush=True)
        return previous

    geo = geometry(config)
    save_json(RAW / "pilot_geometry.json", geo)
    query = {"collections": ["landsat-c2-l2"], "bbox": config["pilot_bbox_wgs84"],
             "datetime": config["summer_start"]+"T00:00:00Z/"+config["summer_end"]+"T00:00:00Z",
             "query": {"eo:cloud_cover": {"lt": config["max_scene_cloud_percent"]},
                       "platform": {"in": ["landsat-8", "landsat-9"]}}, "limit": 100}
    response = json_request("POST", STAC + "/search", json=query)
    if any(x.get("rel") == "next" for x in response.get("links", [])):
        raise RuntimeError("Search has more than one page; narrow dates or implement pagination before selection.")
    items = [x for x in response["features"]
             if x["properties"].get("landsat:correction") == "L2SP" and x["id"].endswith("_T1")]
    items.sort(key=lambda x: (x["properties"]["eo:cloud_cover"], x["properties"]["datetime"], x["id"]))
    save_json(RAW / "landsat/search_results.json", {"query": query, "features": items})
    trials = []
    print("L2SP Tier 1 summer candidates:", len(items), flush=True)
    for item in items:
        print("Checking local quality:", item["id"], flush=True)
        bands = {"ST_B10": "lwir11", "QA_PIXEL": "qa_pixel", "QA_RADSAT": "qa_radsat"}
        native = {name: read_asset(item["assets"][key], geo["context_bounds"], geo["crs"])
                  for name, key in bands.items()}
        dn, transform, crs, _ = native["ST_B10"]
        for arr, other_transform, other_crs, _ in native.values():
            if arr.shape != dn.shape or transform != other_transform or crs != other_crs:
                raise RuntimeError("Landsat band grids do not match.")
        valid = landsat_valid(dn, native["QA_PIXEL"][0], native["QA_RADSAT"][0])
        # Use only pixel centers in the analysis rectangle for scene selection.
        cols, rows = np.meshgrid(np.arange(dn.shape[1])+0.5, np.arange(dn.shape[0])+0.5)
        xs = transform.c + transform.a*cols
        ys = transform.f + transform.e*rows
        pilot_bounds = transform_bounds(geo["crs"], crs, *geo["pilot_bounds"])
        inside = ((xs >= pilot_bounds[0]) & (xs < pilot_bounds[2]) &
                  (ys >= pilot_bounds[1]) & (ys < pilot_bounds[3]))
        fraction = float(valid[inside].mean())
        trial = {"stac_id": item["id"], "datetime": item["properties"]["datetime"],
                 "scene_cloud_percent": item["properties"]["eo:cloud_cover"],
                 "pilot_valid_fraction": fraction}
        trials.append(trial)
        REPORTS.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(trials).to_csv(REPORTS / "landsat_candidate_checks.csv", index=False)
        print("Pilot valid fraction:", round(fraction, 4), flush=True)
        if fraction < config["min_pilot_valid_fraction"]:
            continue
        # Save temperature uncertainty and cloud distance for later QA decisions.
        for name, key in [("ST_QA", "qa"), ("ST_CDIST", "cdist")]:
            native[name] = read_asset(item["assets"][key], geo["context_bounds"], geo["crs"])
            bands[name] = key
        folder = RAW / "landsat" / item["id"]
        records = []
        for name, (array, trans, source_crs, nodata) in native.items():
            path = folder / (name + ".tif")
            write_raster(path, array, trans, source_crs, nodata, name,
                         source_scene=item["id"], values="original digital numbers; native grid crop")
            records.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                            "sha256": sha256(path), "asset_key": bands[name],
                            "source_url": item["assets"][bands[name]]["href"]})
        parts = item["id"].split("_")
        sensor = "LC08" if item["properties"]["platform"] == "landsat-8" else "LC09"
        ee_id = f"LANDSAT/{sensor}/C02/T1_L2/{sensor}_{parts[2]}_{parts[3]}"
        processed = prepare_temperature(config, native, valid, item["id"])
        records.append({"path": str(processed.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": sha256(processed), "role": "quality-masked aligned Celsius raster"})
        summary = {**trial, "provider": "Microsoft Planetary Computer public USGS mirror",
                   "earth_engine_id": ee_id, "config_signature": signature(config),
                   "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                   "selection_rule": "Lowest scene cloud cover first; first pilot-valid fraction >= configured minimum.",
                   "qa_rule": "ST_B10 > 0; QA_PIXEL bits 0..5 all zero; QA_RADSAT == 0",
                   "temperature_formula": "ST_B10 * 0.00341802 + 149 - 273.15",
                   "geometry": geo, "files": records, "stac_properties": item["properties"]}
        save_json(manifest_path, summary)
        print("Saved real Landsat data:", item["id"], flush=True)
        return summary
    raise RuntimeError("No candidate meets the pilot valid-area threshold.")
