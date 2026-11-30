"""Single entry point for Project 2 preparation and explicitly selected experiments."""
import argparse
import json
import sys

from src.common import ROOT, RAW, load_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="Optional YAML override; each mode has a documented default")
    parser.add_argument("--project", help="Registered Google Cloud project ID")
    parser.add_argument("--mode", choices=["status", "auth", "download-landsat", "download-dw",
                                         "download-dem", "download-all", "validate", "inspect-grids", "download-reference", "aggregate-temperature", "prepare-training", "train-baselines", "train-random-forest", "compare-layouts"], default="status")
    args = parser.parse_args()
    defaults = {"prepare-training": "configs/pretraining.yaml", "train-baselines": "configs/baselines.yaml",
                "train-random-forest": "configs/random_forest.yaml",
                "compare-layouts": "configs/layout_matching.yaml"}
    config_path = args.config or defaults.get(args.mode, "configs/project2.yaml")
    config = load_config(config_path)
    if args.mode == "status":
        print("Project:", ROOT)
        print("Python:", sys.executable)
        for name, manifest in [("Landsat", RAW/"landsat/selected_scene.json"),
                               ("Dynamic World", RAW/"dynamic_world/selected_scene.json"),
                               ("SRTM", RAW/"srtm/manifest.json")]:
            print(name + ": " + ("downloaded (run validate to check)" if manifest.exists() else "not downloaded"))
        city = ROOT / "data/processed/study/pretraining_manifest.json"
        if city.exists():
            print("City pretraining:", json.loads(city.read_text(encoding="utf-8"))["counts"])
        return
    if args.mode == "compare-layouts":
        from src.layout_matching import run_layout_matching
        run_layout_matching(config)
        return
    if args.mode == "train-random-forest":
        from src.random_forest import run_random_forest
        run_random_forest(config)
        return
    if args.mode == "train-baselines":
        from src.baselines import run_baselines
        run_baselines(config)
        return
    if args.mode == "prepare-training":
        from src.prepare_training import prepare_training
        prepare_training(config)
        return
    if args.mode == "auth":
        from src.earth_engine import authenticate
        authenticate(config, args.project)
    if args.mode in ["download-landsat", "download-all"]:
        from src.landsat import download
        download(config)
    if args.mode in ["download-dw", "download-all"]:
        from src.earth_engine import dynamic_world
        dynamic_world(config, args.project)
    if args.mode in ["download-dem", "download-all"]:
        from src.earth_engine import srtm
        srtm(config, args.project)
    if args.mode == "download-reference":
        from src.earth_engine import reference_rgb
        reference_rgb(config, args.project)
    if args.mode == "aggregate-temperature":
        from src.temperature import aggregate_temperature
        aggregate_temperature(config)
    if args.mode == "inspect-grids":
        from src.inspect_grids import inspect_grids
        inspect_grids(config)
    if args.mode in ["validate", "download-all"]:
        from src.validate import validate
        validate(config)

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Full URLs can contain short-lived access tokens, so don't echo them.
        message = str(error)
        if "http" in message and ("sig=" in message or "token=" in message):
            message = "Remote raster request failed; inspect network access and retry for a fresh download URL."
        print("ERROR: " + message, file=sys.stderr)
        sys.exit(1)
