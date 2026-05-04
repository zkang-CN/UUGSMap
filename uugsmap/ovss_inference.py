from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from .ugs_ovss import UGSOVSS

_TILE_RE = re.compile(r"_x(?P<x>\d+)_y(?P<y>\d+)_w(?P<w>\d+)_h(?P<h>\d+)")


def parse_tile_position(name: str) -> tuple[int, int, int, int]:
    m = _TILE_RE.search(name)
    if not m:
        raise ValueError(f"Cannot parse tile position from: {name}")
    return tuple(int(m.group(k)) for k in ("x", "y", "w", "h"))


def build_model(
    prompt_path: str | Path,
    device: str | torch.device = "cuda",
    clip_type: str = "CLIP",
    vit_type: str = "B",
    slide_stride: int = 112,
    slide_crop: int = 224,
    prob_thd: float = 0.0,
    logit_scale: float = 50.0,
    use_neighbour_consistency: bool = True,
) -> UGSOVSS:
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = UGSOVSS(
        clip_type=clip_type,
        vit_type=vit_type,
        model_type="CLIP",
        name_path=str(prompt_path),
        device=device,
        prob_thd=prob_thd,
        logit_scale=logit_scale,
        slide_stride=slide_stride,
        slide_crop=slide_crop,
        feature_up=True,
        use_neighbour_consistency=use_neighbour_consistency,
    )
    model.eval()
    return model


def infer_png_folder(
    png_dir: str | Path,
    out_dir: str | Path,
    prompt_path: str | Path,
    device: str = "cuda",
    clip_type: str = "CLIP",
    vit_type: str = "B",
    img_size: int = 512,
    skip_existing: bool = True,
) -> Path:
    """Infer binary id masks for all PNG tiles in a folder."""
    png_dir, out_dir = Path(png_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pngs = sorted(png_dir.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNG files found in {png_dir}")

    model = build_model(prompt_path, device=device, clip_type=clip_type, vit_type=vit_type)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
    ])

    with torch.no_grad():
        for png in tqdm(pngs, desc=f"OVSS {png_dir.name}"):
            out_png = out_dir / f"{png.stem}_pred_id.png"
            if skip_existing and out_png.exists():
                continue
            image = Image.open(png).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(model.device)
            pred = model.predict(tensor, None)
            pred_np = pred.squeeze().detach().cpu().numpy().astype(np.uint8)
            Image.fromarray(pred_np).save(out_png)
            del tensor, pred
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_dir


def mosaic_tile_predictions(
    original_tif: str | Path,
    tile_tif_dir: str | Path,
    pred_png_dir: str | Path,
    out_tif: str | Path,
    pred_suffix: str = "_pred_id.png",
    nodata_value: int = 255,
) -> Path:
    """Mosaic tile-level prediction PNGs back to one georeferenced raster."""
    original_tif, tile_tif_dir, pred_png_dir, out_tif = map(Path, [original_tif, tile_tif_dir, pred_png_dir, out_tif])
    out_tif.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(original_tif) as src:
        profile = src.profile.copy()
        height, width = src.height, src.width
    mosaic = np.full((height, width), nodata_value, dtype=np.uint8)
    counts = np.zeros((height, width), dtype=np.uint16)

    tile_tifs = sorted([*tile_tif_dir.glob("*.tif"), *tile_tif_dir.glob("*.tiff")])
    for tile in tqdm(tile_tifs, desc=f"Mosaicking {tile_tif_dir.name}"):
        pred_path = pred_png_dir / f"{tile.stem}{pred_suffix}"
        if not pred_path.exists():
            continue
        x0, y0, w, h = parse_tile_position(tile.stem)
        pred = np.array(Image.open(pred_path))
        if pred.shape[:2] != (h, w):
            pred = np.array(Image.fromarray(pred).resize((w, h), resample=Image.NEAREST))
        window = mosaic[y0:y0 + h, x0:x0 + w]
        cnt = counts[y0:y0 + h, x0:x0 + w]
        valid = pred != nodata_value
        # Majority vote for overlap. For binary masks, accumulating green votes is enough.
        existing_green = np.where(window == 1, cnt, 0)
        new_green = existing_green + ((pred == 1) & valid).astype(np.uint16)
        cnt += valid.astype(np.uint16)
        out = np.where(cnt > 0, (new_green / np.maximum(cnt, 1) >= 0.5).astype(np.uint8), nodata_value)
        mosaic[y0:y0 + h, x0:x0 + w] = out
        counts[y0:y0 + h, x0:x0 + w] = cnt

    profile.update(count=1, dtype="uint8", nodata=nodata_value, compress="lzw")
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(mosaic, 1)
    return out_tif
