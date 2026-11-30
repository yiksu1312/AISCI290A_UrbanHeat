"""Shared project paths and a reproducible projected pilot grid."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from dotenv import load_dotenv
from pyproj import Transformer
import yaml

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

def load_config(path="configs/project2.yaml"):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return yaml.safe_load(path.read_text(encoding="utf-8"))

def signature(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def geometry(config):
    transformer = Transformer.from_crs("EPSG:4326", config["crs"], always_xy=True)
    west, south, east, north = transformer.transform_bounds(*config["pilot_bbox_wgs84"])
    size = config["grid_size_m"]
    pilot = [math.floor(west / size)*size, math.floor(south / size)*size,
             math.ceil(east / size)*size, math.ceil(north / size)*size]
    buffer = config["context_buffer_m"]
    context = [pilot[0]-buffer, pilot[1]-buffer, pilot[2]+buffer, pilot[3]+buffer]
    return {"crs": config["crs"], "requested_bbox_wgs84": config["pilot_bbox_wgs84"],
            "pilot_bounds": pilot, "context_bounds": context,
            "grid_size_m": size, "context_buffer_m": buffer}

def raster_grid(bounds, resolution):
    west, south, east, north = bounds
    width = round((east-west)/resolution)
    height = round((north-south)/resolution)
    return Affine(resolution, 0, west, 0, -resolution, north), width, height

def write_raster(path, array, transform, crs, nodata, description, **tags):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=array.shape[1], height=array.shape[0],
                       count=1, dtype=array.dtype, crs=crs, transform=transform,
                       nodata=nodata, compress="deflate") as dst:
        dst.write(array, 1)
        dst.set_band_description(1, description)
        dst.update_tags(**{k:str(v) for k,v in tags.items()})

def landsat_valid(dn, qa_pixel, qa_radsat):
    # Bits 0..5: fill, dilated cloud, cirrus, cloud, shadow, snow.
    return (dn > 0) & ((qa_pixel.astype("uint16") & 63) == 0) & (qa_radsat == 0)

def temperature_c(dn):
    return dn.astype("float32") * 0.00341802 + 149.0 - 273.15
