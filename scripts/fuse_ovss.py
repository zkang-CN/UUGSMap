import argparse, yaml
from pathlib import Path
from uugsmap.fusion import spatial_intersection_fusion

parser = argparse.ArgumentParser(description="Fuse true- and false-color OVSS mosaics by spatial intersection.")
parser.add_argument("--config", default="configs/demo.yaml")
parser.add_argument("--true", default=None)
parser.add_argument("--false", default=None)
parser.add_argument("--out", default=None)
args = parser.parse_args()
cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
mosaic_root = Path(cfg["paths"]["mosaic_root"])
true_tif = args.true or mosaic_root / "mosaic_true_vote.tif"
false_tif = args.false or mosaic_root / "mosaic_false_vote.tif"
out_tif = args.out or mosaic_root / "mosaic_intersection_vote.tif"
spatial_intersection_fusion(true_tif, false_tif, out_tif, green_value=cfg["fusion"]["green_value"], background_value=cfg["fusion"]["background_value"], nodata_value=cfg["fusion"]["nodata_value"])
