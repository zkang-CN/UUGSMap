import argparse, yaml
from uugsmap.render import batch_render_true_false

parser = argparse.ArgumentParser(description="Render true-color and false-color PNG tiles.")
parser.add_argument("--config", default="configs/demo.yaml")
args = parser.parse_args()
cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
batch_render_true_false(
    cfg["paths"]["tile_root"],
    cfg["paths"]["rendered_root"],
    true_bands=cfg["render"]["true_bands"],
    false_bands=cfg["render"]["false_bands"],
    p_low=cfg["render"]["percentile_low"],
    p_high=cfg["render"]["percentile_high"],
    skip_existing=cfg["render"].get("skip_existing", True),
)
