from pathlib import Path
import argparse, yaml
from uugsmap.ovss_inference import infer_png_folder, mosaic_tile_predictions
from uugsmap.fusion import spatial_intersection_fusion

parser = argparse.ArgumentParser(description="Run UGS-OVSS on true/false-color tile folders and mosaic outputs.")
parser.add_argument("--config", default="configs/demo.yaml")
parser.add_argument("--city", default=None, help="City folder name. Defaults to project.city_name.")
args = parser.parse_args()
cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
city = args.city or cfg["project"]["city_name"]

rendered_root = Path(cfg["paths"]["rendered_root"])
pred_root = Path(cfg["paths"]["pred_root"])
mosaic_root = Path(cfg["paths"]["mosaic_root"])
tile_root = Path(cfg["paths"]["tile_root"])
orig_tif = Path(cfg["input"]["original_tif"])

true_png_dir = rendered_root / f"{city}_True"
false_png_dir = rendered_root / f"{city}_False"
true_pred_dir = pred_root / f"{city}_True_pred"
false_pred_dir = pred_root / f"{city}_False_pred"

infer_png_folder(true_png_dir, true_pred_dir, cfg["ovss"]["true_prompt"], device=cfg["ovss"]["device"], clip_type=cfg["ovss"]["clip_type"], vit_type=cfg["ovss"]["vit_type"], img_size=cfg["ovss"]["img_size"], skip_existing=cfg["ovss"].get("skip_existing", True))
infer_png_folder(false_png_dir, false_pred_dir, cfg["ovss"]["false_prompt"], device=cfg["ovss"]["device"], clip_type=cfg["ovss"]["clip_type"], vit_type=cfg["ovss"]["vit_type"], img_size=cfg["ovss"]["img_size"], skip_existing=cfg["ovss"].get("skip_existing", True))

mosaic_root.mkdir(parents=True, exist_ok=True)
true_mosaic = mosaic_tile_predictions(orig_tif, tile_root / city, true_pred_dir, mosaic_root / "mosaic_true_vote.tif")
false_mosaic = mosaic_tile_predictions(orig_tif, tile_root / city, false_pred_dir, mosaic_root / "mosaic_false_vote.tif")
spatial_intersection_fusion(true_mosaic, false_mosaic, mosaic_root / "mosaic_intersection_vote.tif", green_value=cfg["fusion"]["green_value"], background_value=cfg["fusion"]["background_value"], nodata_value=cfg["fusion"]["nodata_value"])
