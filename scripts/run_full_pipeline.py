from pathlib import Path
import argparse, yaml
from uugsmap.io import batch_crop_tifs
from uugsmap.render import batch_render_true_false
from uugsmap.ovss_inference import infer_png_folder, mosaic_tile_predictions
from uugsmap.fusion import spatial_intersection_fusion
from uugsmap.svim import run_svim_single
from uugsmap.visualize import plot_svim_histogram
from uugsmap.evaluation import evaluate_points

parser = argparse.ArgumentParser(description="Run the complete UUGSMap workflow for one city.")
parser.add_argument("--config", default="configs/demo.yaml")
args = parser.parse_args()
cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
city = cfg["project"]["city_name"]

batch_crop_tifs(cfg["input"]["original_tif_dir"], cfg["paths"]["tile_root"], cfg["crop"]["tile_size"], cfg["crop"]["stride"], cfg["crop"].get("skip_existing", True))
batch_render_true_false(cfg["paths"]["tile_root"], cfg["paths"]["rendered_root"], cfg["render"]["true_bands"], cfg["render"]["false_bands"], cfg["render"]["percentile_low"], cfg["render"]["percentile_high"], cfg["render"].get("skip_existing", True))

if cfg["ovss"].get("enabled", True):
    rendered_root = Path(cfg["paths"]["rendered_root"])
    pred_root = Path(cfg["paths"]["pred_root"])
    mosaic_root = Path(cfg["paths"]["mosaic_root"])
    tile_root = Path(cfg["paths"]["tile_root"])
    orig_tif = Path(cfg["input"]["original_tif"])
    true_pred_dir = pred_root / f"{city}_True_pred"
    false_pred_dir = pred_root / f"{city}_False_pred"
    infer_png_folder(rendered_root / f"{city}_True", true_pred_dir, cfg["ovss"]["true_prompt"], device=cfg["ovss"]["device"], clip_type=cfg["ovss"]["clip_type"], vit_type=cfg["ovss"]["vit_type"], img_size=cfg["ovss"]["img_size"], skip_existing=cfg["ovss"].get("skip_existing", True))
    infer_png_folder(rendered_root / f"{city}_False", false_pred_dir, cfg["ovss"]["false_prompt"], device=cfg["ovss"]["device"], clip_type=cfg["ovss"]["clip_type"], vit_type=cfg["ovss"]["vit_type"], img_size=cfg["ovss"]["img_size"], skip_existing=cfg["ovss"].get("skip_existing", True))
    true_mosaic = mosaic_tile_predictions(orig_tif, tile_root / city, true_pred_dir, mosaic_root / "mosaic_true_vote.tif")
    false_mosaic = mosaic_tile_predictions(orig_tif, tile_root / city, false_pred_dir, mosaic_root / "mosaic_false_vote.tif")
    spatial_intersection_fusion(true_mosaic, false_mosaic, mosaic_root / "mosaic_intersection_vote.tif", green_value=cfg["fusion"]["green_value"], background_value=cfg["fusion"]["background_value"], nodata_value=cfg["fusion"]["nodata_value"])

svim_root = Path(cfg["paths"]["svim_root"])
out_tif = svim_root / cfg["svim"].get("output_name", "green_mask_svim.tif")
ovss_tif = Path(cfg["paths"]["mosaic_root"]) / "mosaic_intersection_vote.tif"
info = run_svim_single(cfg["input"]["vegetation_index_tif"], ovss_tif, out_tif, band_index=cfg["svim"]["band_index"], value_range=tuple(cfg["svim"]["value_range"]), min_region_size=cfg["svim"].get("min_region_size", 0))
plot_svim_histogram(cfg["input"]["vegetation_index_tif"], ovss_tif, svim_root / "svim_histogram.png", threshold=info["threshold"], band_index=cfg["svim"]["band_index"], value_range=tuple(cfg["svim"]["value_range"]))

if cfg.get("evaluation", {}).get("enabled", False):
    out_csv = Path(cfg["paths"]["eval_root"]) / "point_metrics.csv"
    metrics = evaluate_points(out_tif, cfg["input"]["validation_points"], out_csv=out_csv, label_field=cfg["evaluation"]["label_field"], green_value=cfg["evaluation"]["green_value"])
    print(metrics)
print("SVIM threshold:", info["threshold"])
print("Output:", out_tif)
