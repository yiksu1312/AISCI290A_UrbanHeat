"""Fetch the city boundary and selected images for the larger study.

Input: explicit source IDs and fixed study settings.
Output: original rasters and manifests under data/raw/study.
The original pilot files remain available for teaching and comparison.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
import requests
import shapely
from shapely.geometry import shape, box, mapping
import ee

from .common import ROOT, RAW, PROCESSED, save_json, sha256, write_raster
from .earth_engine import initialize, export_tiff
from .landsat import read_asset, STAC, json_request
from .spatial_split import assign_spatial_roles

def study_paths():
    """Keep the larger study separate from earlier pilot outputs."""
    return RAW/"study", PROCESSED/"study", ROOT/"reports/pretraining"

def fetch_boundary(settings):
    raw, _, _ = study_paths()
    folder = raw/"boundary"
    path = folder/"irvine_2025.geojson"
    if not path.exists():
        params = {"where":"STATE='06' AND NAME='Irvine city'","outFields":"*",
                  "outSR":"4326","returnGeometry":"true","f":"geojson"}
        response = requests.get(settings["boundary_layer_url"]+"/query",params=params,timeout=90)
        response.raise_for_status()
        data = response.json()
        if len(data.get("features",[])) != 1:
            raise ValueError("Official boundary query did not return one Irvine feature.")
        save_json(path,data)
        save_json(folder/"source.json",{"url":settings["boundary_layer_url"]+"/query",
                  "query":params,"boundary_vintage":"ACS 2025 / January 1, 2025",
                  "properties":data["features"][0]["properties"]})
    data = json.loads(path.read_text(encoding="utf-8"))
    geographic = shape(data["features"][0]["geometry"])
    projected = shapely.transform(geographic,
        Transformer.from_crs("EPSG:4326",settings["crs"],always_xy=True).transform,interleaved=False)
    if not projected.is_valid:
        raise ValueError("City boundary geometry is invalid; do not repair it silently.")
    return projected, geographic, path

def prepare_study_geometry(config):
    """Lock geography and spatial roles before expanded temperature EDA."""
    settings = config["study"]
    raw, processed, report = study_paths()
    for p in [raw,processed,report]:
        p.mkdir(parents=True,exist_ok=True)
    city, geographic, source = fetch_boundary(settings)
    size = settings["grid_size_m"]
    bounds = [math.floor(city.bounds[0]/size)*size,math.floor(city.bounds[1]/size)*size,
              math.ceil(city.bounds[2]/size)*size,math.ceil(city.bounds[3]/size)*size]
    buffer = settings["context_buffer_m"]
    geo = {"crs":settings["crs"],"pilot_bounds":bounds,
           "context_bounds":[bounds[0]-buffer,bounds[1]-buffer,bounds[2]+buffer,bounds[3]+buffer],
           "grid_size_m":size,"context_buffer_m":buffer,
           "scope":"Complete 300 m cells inside the official 2025 Irvine city boundary"}
    rows = []
    partial = 0
    for y in range(bounds[1],bounds[3],size):
        for x in range(bounds[0],bounds[2],size):
            cell = box(x,y,x+size,y+size)
            if city.covers(cell):
                rows.append({"grid_id":f"utm11n_{x}_{y}_{size}","easting_min":x,"northing_min":y,
                             "center_x":x+size/2,"center_y":y+size/2})
            elif city.intersects(cell):
                partial += 1
    grids, split = assign_spatial_roles(pd.DataFrame(rows),settings["split"],size)
    plan = {"geometry":geo,"boundary_sha256":sha256(source),"split":split,
            "city_area_km2":city.area/1e6,"full_cell_count":len(grids),
            "partial_boundary_cells_excluded":partial,
            "settings":settings}
    lock = processed/"geography_lock.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != plan:
        raise ValueError("Study geography/settings changed after split lock. Review before replacing it.")
    save_json(lock,plan)
    grids.to_csv(processed/"grid_inventory.csv",index=False)
    converter = Transformer.from_crs(settings["crs"],"EPSG:4326",always_xy=True)
    features = []
    for row in grids.itertuples():
        polygon = shapely.transform(box(row.easting_min,row.northing_min,row.easting_min+size,row.northing_min+size),
                                    converter.transform,interleaved=False)
        features.append({"type":"Feature","properties":{"grid_id":row.grid_id,"role":row.role,
                          "cv_fold":int(row.cv_fold),"block_id":row.block_id},"geometry":mapping(polygon)})
    save_json(processed/"study_grids.geojson",{"type":"FeatureCollection","features":features})
    print("Locked city geometry:",len(grids),"complete grids;",split["geometry_counts"],flush=True)
    return grids, plan

def _reuse(manifest_path, expected):
    """Only reuse files if their recorded source, geometry and hashes still match."""
    if not manifest_path.exists():
        return None
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    for k,v in expected.items():
        if saved.get(k) != v:
            raise ValueError("Existing study input has different "+k)
    for f in saved["files"]:
        if sha256(ROOT/f["path"]) != f["sha256"]:
            raise ValueError("Study file integrity failure: "+f["path"])
    return saved

def download_study_rasters(config, plan):
    """Use the same selected dates as the pilot, over the larger buffered extent."""
    settings = config["study"]
    geo = plan["geometry"]
    raw,_,_ = study_paths()
    scene_id = settings["landsat_scene_id"]
    path = raw/"landsat/manifest.json"
    expected = {"scene_id":scene_id,"geometry":geo}
    if _reuse(path,expected) is None:
        item = json_request("GET",STAC+"/collections/landsat-c2-l2/items/"+scene_id)
        save_json(raw/"landsat/stac_item.json",item)
        files=[]
        for band,key in [("ST_B10","lwir11"),("QA_PIXEL","qa_pixel"),("QA_RADSAT","qa_radsat"),
                         ("ST_QA","qa"),("ST_CDIST","cdist")]:
            array,transform,crs,nodata=read_asset(item["assets"][key],geo["context_bounds"],geo["crs"])
            out=raw/"landsat"/(band+".tif")
            write_raster(out,array,transform,crs,nodata,band,source_scene=scene_id,
                         values="Original DN, native grid crop")
            files.append({"path":out.relative_to(ROOT).as_posix(),"sha256":sha256(out),
                          "source_url":item["assets"][key]["href"]})
        save_json(path,{**expected,"datetime":item["properties"]["datetime"],"files":files})
        print("Downloaded native study Landsat bands.",flush=True)
    ee_ready = False
    dw_id=settings["dynamic_world_image_id"]
    path=raw/"dynamic_world/manifest.json"
    expected={"image_id":dw_id,"geometry":geo}
    if _reuse(path,expected) is None:
        initialize(config)
        ee_ready = True
        img=ee.Image(dw_id)
        specs=[
            (img.select("label").unmask(255,False).toUint8(),"label_10m.tif",255),
            (img.select("label").mask().unmask(0,False).toUint8(),"valid_mask_10m.tif",None),
            (img.select(["water","trees","grass","flooded_vegetation","crops","shrub_and_scrub",
                         "built","bare","snow_and_ice"]).reduce(ee.Reducer.max())
                 .unmask(-9999,False).toFloat(),"top1_probability_10m.tif",-9999)]
        files=[export_tiff(image,raw/"dynamic_world"/name,geo,10,nodata,name) for image,name,nodata in specs]
        props=img.toDictionary(["system:time_start","dynamicworld_algorithm_version","qa_algorithm_version"]).getInfo()
        save_json(path,{**expected,"properties":props,"files":files})
        print("Downloaded study Dynamic World labels and quality bands.",flush=True)
    path=raw/"srtm/manifest.json"
    expected={"image_id":"USGS/SRTMGL1_003","geometry":geo}
    if _reuse(path,expected) is None:
        if not ee_ready:
            initialize(config)
        record=export_tiff(ee.Image(expected["image_id"]).select("elevation").unmask(-32768,False).toInt16(),
                           raw/"srtm/elevation_30m.tif",geo,30,-32768,"SRTM elevation m")
        save_json(path,{**expected,"files":[record],"observation_period":"February 2000"})
        print("Downloaded study elevation.",flush=True)
    return geo
