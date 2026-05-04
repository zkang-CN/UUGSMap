from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
from PIL import Image
from tqdm import tqdm

from .io import ensure_dir


def percentile_stretch_rgb(arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """Convert a 3-band array [3,H,W] to uint8 RGB by percentile stretching."""
    if arr.shape[0] != 3:
        raise ValueError(f"Expected 3 bands, got shape {arr.shape}")
    out = np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.uint8)
    for i in range(3):
        band = arr[i].astype(np.float32)
        valid = np.isfinite(band)
        if not np.any(valid):
            continue
        lo, hi = np.percentile(band[valid], [p_low, p_high])
        if hi <= lo:
            scaled = np.zeros_like(band, dtype=np.float32)
        else:
            scaled = (band - lo) / (hi - lo)
        out[..., i] = (np.clip(scaled, 0, 1) * 255).astype(np.uint8)
    return out


def render_tile_png(
    tif_path: str | Path,
    out_path: str | Path,
    bands: Sequence[int],
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> Path:
    tif_path = Path(tif_path)
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    with rasterio.open(tif_path) as src:
        arr = src.read(list(bands))
    rgb = percentile_stretch_rgb(arr, p_low=p_low, p_high=p_high)
    Image.fromarray(rgb).save(out_path)
    return out_path


def render_folder_true_false(
    tile_dir: str | Path,
    out_root: str | Path,
    true_bands: Sequence[int] = (1, 2, 3),
    false_bands: Sequence[int] = (4, 1, 2),
    p_low: float = 2.0,
    p_high: float = 98.0,
    skip_existing: bool = True,
) -> tuple[Path, Path]:
    """Render one tile folder into true-color and false-color PNG folders."""
    tile_dir = Path(tile_dir)
    out_root = Path(out_root)
    true_dir = ensure_dir(out_root / f"{tile_dir.name}_True")
    false_dir = ensure_dir(out_root / f"{tile_dir.name}_False")
    tifs = sorted([*tile_dir.glob("*.tif"), *tile_dir.glob("*.tiff")])
    if not tifs:
        raise FileNotFoundError(f"No tile GeoTIFF files found in {tile_dir}")

    for tif in tqdm(tifs, desc=f"Rendering {tile_dir.name}", leave=False):
        true_out = true_dir / f"{tif.stem}.png"
        false_out = false_dir / f"{tif.stem}.png"
        if not (skip_existing and true_out.exists()):
            render_tile_png(tif, true_out, true_bands, p_low, p_high)
        if not (skip_existing and false_out.exists()):
            render_tile_png(tif, false_out, false_bands, p_low, p_high)
    return true_dir, false_dir


def batch_render_true_false(
    tile_root: str | Path,
    out_root: str | Path,
    true_bands: Sequence[int] = (1, 2, 3),
    false_bands: Sequence[int] = (4, 1, 2),
    p_low: float = 2.0,
    p_high: float = 98.0,
    skip_existing: bool = True,
) -> list[tuple[Path, Path]]:
    tile_root = Path(tile_root)
    folders = sorted([p for p in tile_root.iterdir() if p.is_dir()])
    if not folders:
        raise FileNotFoundError(f"No tile folders found in {tile_root}")
    return [
        render_folder_true_false(folder, out_root, true_bands, false_bands, p_low, p_high, skip_existing)
        for folder in tqdm(folders, desc="Batch rendering")
    ]
