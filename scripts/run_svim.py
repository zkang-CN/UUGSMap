from pathlib import Path
import argparse, yaml
from uugsmap.svim import run_svim_single
from uugsmap.visualize import plot_svim_histogram

parser = argparse.ArgumentParser(description="Run SVIM with Gaussian Intersection thresholding.")
parser.add_argument("--config", default="configs/demo.yaml")
args = parser.parse_args()
cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
svim_root = Path(cfg["paths"]["svim_root"])
out_tif = svim_root / cfg["svim"].get("output_name", "green_mask_svim.tif")
ovss_tif = Path(cfg["paths"]["mosaic_root"]) / "mosaic_intersection_vote.tif"
info = run_svim_single(
    cfg["input"]["vegetation_index_tif"],
    ovss_tif,
    out_tif,
    band_index=cfg["svim"]["band_index"],
    value_range=tuple(cfg["svim"]["value_range"]),
    min_region_size=cfg["svim"].get("min_region_size", 0),
)
plot_svim_histogram(cfg["input"]["vegetation_index_tif"], ovss_tif, svim_root / "svim_histogram.png", threshold=info["threshold"], band_index=cfg["svim"]["band_index"], value_range=tuple(cfg["svim"]["value_range"]))
print(info)
