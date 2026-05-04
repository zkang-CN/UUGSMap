from pathlib import Path
import argparse, yaml
from uugsmap.evaluation import evaluate_points

parser = argparse.ArgumentParser(description="Evaluate green-space map with point samples.")
parser.add_argument("--config", default="configs/demo.yaml")
args = parser.parse_args()
cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
pred_tif = Path(cfg["paths"]["svim_root"]) / cfg["svim"].get("output_name", "green_mask_svim.tif")
out_csv = Path(cfg["paths"]["eval_root"]) / "point_metrics.csv"
metrics = evaluate_points(pred_tif, cfg["input"]["validation_points"], out_csv=out_csv, label_field=cfg["evaluation"]["label_field"], green_value=cfg["evaluation"]["green_value"])
print(metrics)
