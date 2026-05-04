from pathlib import Path
import argparse, yaml
from uugsmap.io import batch_crop_tifs

parser = argparse.ArgumentParser(description="Crop city-scale GeoTIFFs into georeferenced tiles.")
parser.add_argument("--config", default="configs/demo.yaml")
args = parser.parse_args()
cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
batch_crop_tifs(
    cfg["input"]["original_tif_dir"],
    cfg["paths"]["tile_root"],
    tile_size=cfg["crop"]["tile_size"],
    stride=cfg["crop"]["stride"],
    skip_existing=cfg["crop"].get("skip_existing", True),
)
