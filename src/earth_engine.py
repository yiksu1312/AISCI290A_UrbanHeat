"""Authenticated downloads of the original Dynamic World and SRTM products."""
import json
import os
from datetime import datetime, timezone

import ee
import numpy as np
import rasterio
import requests

from .common import ROOT, RAW, REPORTS, geometry, raster_grid, save_json, sha256

SCOPES = ["https://www.googleapis.com/auth/earthengine",
          "https://www.googleapis.com/auth/cloud-platform"]

def initialize(config, project=None):
    project = project or os.environ.get("EE_PROJECT_ID") or config.get("earth_engine_project")
    if not project:
        raise RuntimeError("Earth Engine registration required. Then pass --project YOUR_PROJECT_ID.")
    ee.Initialize(project=project)
    return project

def authenticate(config, project=None):
    project = project or os.environ.get("EE_PROJECT_ID") or config.get("earth_engine_project")
    if not project:
        raise RuntimeError("Register your Cloud project first, then supply --project YOUR_PROJECT_ID.")
    ee.Authenticate(auth_mode="localhost", scopes=SCOPES)
    ee.Initialize(project=project)
    # Save only the non-secret project ID here. OAuth tokens stay in the official SDK location.
    from dotenv import set_key
    set_key(str(ROOT / ".env"), "EE_PROJECT_ID", project)
    print("Earth Engine access verified for:", project)

def rectangle(bounds, crs):
    return ee.Geometry.Rectangle(bounds, proj=crs, geodesic=False)

def export_tiff(image, path, geo, resolution, nodata, description):
    transform, width, height = raster_grid(geo["context_bounds"], resolution)
    if width > 10000 or height > 10000 or width*height*4 > 30*1024*1024:
        raise RuntimeError("Pilot exceeds direct-download limits; use tiled or batch export.")
    params = {"crs": geo["crs"], "crs_transform": list(transform)[:6],
              "dimensions": [width, height], "format": "GEO_TIFF"}
    # EE's default reprojection uses nearest neighbour. Never interpolate labels.
    url = image.getDownloadURL(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 240)) as response:
        response.raise_for_status()
        with partial.open("wb") as output:
            for chunk in response.iter_content(1024*1024):
                output.write(chunk)
    with rasterio.open(partial, "r+") as dataset:
        if (dataset.crs != rasterio.crs.CRS.from_string(geo["crs"]) or
            dataset.width != width or dataset.height != height or
            not dataset.transform.almost_equals(transform)):
            raise RuntimeError("Earth Engine export grid mismatch.")
        dataset.nodata = nodata
        dataset.set_band_description(1, description)
    partial.replace(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path),
            "resolution_m": resolution, "nodata": nodata}

def dynamic_world(config, project=None):
    initialize(config, project)
    manifest_path = RAW / "dynamic_world/selected_scene.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["geometry"] != geometry(config):
            raise RuntimeError("Existing Dynamic World geometry differs from config.")
        for f in existing["files"]:
            if sha256(ROOT/f["path"]) != f["sha256"]:
                raise RuntimeError("Dynamic World file changed: "+f["path"])
        print("Verified existing Dynamic World download:", existing["image_id"])
        return existing
    landsat_path = RAW / "landsat/selected_scene.json"
    if not landsat_path.exists():
        raise RuntimeError("Download and select Landsat first.")
    landsat = json.loads(landsat_path.read_text(encoding="utf-8"))
    geo = geometry(config)
    target_date = ee.Date(landsat["datetime"])
    pilot = rectangle(geo["pilot_bounds"], geo["crs"])
    window = config["dynamic_world_window_days"]
    collection = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(pilot)
                  .filterDate(target_date.advance(-window, "day"), target_date.advance(window, "day")))
    def quality(image):
        coverage = image.select("label").mask().unmask(0, False).reduceRegion(
            reducer=ee.Reducer.mean(), geometry=pilot, scale=10, crs=geo["crs"],
            maxPixels=10000000).get("label")
        delta = image.date().difference(target_date, "day").abs()
        return image.set({"pilot_valid_fraction": coverage, "date_delta_days": delta})
    collection = collection.map(quality)
    n = collection.size().getInfo()
    if n == 0:
        raise RuntimeError("No Dynamic World scenes in the configured date window.")
    if n > 100:
        raise RuntimeError("Too many Dynamic World scenes; narrow the pilot/date window.")
    infos = collection.toList(n).map(lambda image: ee.Image(image).toDictionary(
        ["system:index", "system:time_start", "pilot_valid_fraction", "date_delta_days",
         "dynamicworld_algorithm_version", "qa_algorithm_version"])).getInfo()
    infos.sort(key=lambda x: (x["date_delta_days"], -float(x.get("pilot_valid_fraction") or 0), x["system:index"]))
    save_json(RAW / "dynamic_world/candidate_scenes.json", infos)
    candidates = [x for x in infos if (x.get("pilot_valid_fraction") or 0) >= config["dynamic_world_min_valid_fraction"]]
    requested = config.get("dynamic_world_image_id")
    if requested:
        candidates = [x for x in candidates if requested.endswith("/"+x["system:index"])]
    if not candidates:
        raise RuntimeError("No Dynamic World image meets the pilot coverage threshold; review candidates.")
    chosen = candidates[0]
    image_id = "GOOGLE/DYNAMICWORLD/V1/" + chosen["system:index"]
    image = ee.Image(image_id)
    folder = RAW / "dynamic_world"
    records = [
        export_tiff(image.select("label").unmask(255, False).toUint8(),
                    folder/"label_10m.tif", geo, 10, 255, "dynamic_world_label"),
        export_tiff(image.select("label").mask().unmask(0, False).toUint8(),
                    folder/"valid_mask_10m.tif", geo, 10, None, "source_valid_mask"),
        export_tiff(image.select(["water","trees","grass","flooded_vegetation","crops",
                                  "shrub_and_scrub","built","bare","snow_and_ice"])
                    .reduce(ee.Reducer.max()).unmask(-9999, False).toFloat(),
                    folder/"top1_probability_10m.tif", geo, 10, -9999, "top1_probability")]
    result = {"image_id": image_id, "landsat_scene": landsat["stac_id"],
              "source_properties": chosen, "geometry": geo, "files": records,
              "selection_rule": "Nearest timestamp to selected Landsat, among images meeting local valid-area threshold.",
              "probability_threshold": None,
              "labels": {"0":"water","1":"trees","2":"grass","3":"flooded_vegetation",
                         "4":"crops","5":"shrub_and_scrub","6":"built","7":"bare","8":"snow_and_ice"},
              "downloaded_at_utc": datetime.now(timezone.utc).isoformat()}
    save_json(manifest_path, result)
    print("Saved real Dynamic World data:", image_id)
    return result

def srtm(config, project=None):
    initialize(config, project)
    geo = geometry(config)
    folder = RAW / "srtm"
    records = [export_tiff(ee.Image("USGS/SRTMGL1_003").select("elevation")
                           .unmask(-32768, False).toInt16(),
                           folder/"elevation_30m.tif", geo, 30, -32768, "srtm_elevation_m")]
    result = {"image_id": "USGS/SRTMGL1_003", "units": "m",
              "observation_period": "2000-02-11/2000-02-22",
              "geometry": geo, "files": records,
              "downloaded_at_utc": datetime.now(timezone.utc).isoformat()}
    save_json(folder/"manifest.json", result)
    print("Saved SRTM elevation data.")
    return result


def reference_rgb(config, project=None):
    """Download matching Sentinel-2 RGB bands for visual inspection only."""
    dw_path = RAW / "dynamic_world/selected_scene.json"
    if not dw_path.exists():
        raise RuntimeError("Download Dynamic World before its visual reference.")
    dw = json.loads(dw_path.read_text(encoding="utf-8"))
    source_id = "COPERNICUS/S2_HARMONIZED/" + dw["source_properties"]["system:index"]
    geo = geometry(config)
    folder = RAW / "reference_sentinel2"
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved["image_id"] != source_id or saved["geometry"] != geo:
            raise RuntimeError("Existing RGB reference differs from current scene or geometry.")
        for f in saved["files"]:
            if sha256(ROOT/f["path"]) != f["sha256"]:
                raise RuntimeError("RGB reference integrity failure: "+f["path"])
        print("Verified existing RGB reference:", source_id)
        return saved
    initialize(config, project)
    source = ee.Image(source_id)
    properties = source.toDictionary(["system:index", "system:time_start",
                                      "CLOUDY_PIXEL_PERCENTAGE", "PROCESSING_BASELINE"]).getInfo()
    if properties["system:time_start"] != dw["source_properties"]["system:time_start"]:
        raise RuntimeError("RGB reference acquisition differs from Dynamic World.")
    files = [export_tiff(source.select(band).unmask(0, False).toUint16(),
                         folder/(band+"_10m.tif"), geo, 10, 0,
                         "Sentinel-2 "+band+" TOA DN; reference only")
             for band in ["B4", "B3", "B2"]]
    result = {"image_id": source_id, "purpose": "Visual reference only; not a predictor or independent ground truth",
              "properties": properties, "geometry": geo, "reflectance_scale": 0.0001,
              "files": files, "downloaded_at_utc": datetime.now(timezone.utc).isoformat()}
    save_json(manifest_path, result)
    print("Downloaded matching RGB reference:", source_id)
    return result
