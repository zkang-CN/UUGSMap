from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_tifs(root: str | Path) -> List[Path]:
    root = Path(root)
    return sorted([*root.glob("*.tif"), *root.glob("*.tiff")])


def gen_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Generate sliding-window starts while guaranteeing edge coverage."""
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def crop_tif_to_tiles(
    tif_path: str | Path,
    out_base_dir: str | Path,
    tile_size: int = 512,
    stride: int = 256,
    compress: str = "lzw",
) -> Path:
    """Crop a GeoTIFF into georeferenced tiles.

    Tile names follow ``<image_stem>_x<x0>_y<y0>_w<w>_h<h>.tif`` so that
    later mosaicking can recover tile positions without auxiliary metadata.
    """
    tif_path = Path(tif_path)
    out_base_dir = Path(out_base_dir)
    city_out_dir = ensure_dir(out_base_dir / tif_path.stem)

    with rasterio.open(tif_path) as src:
        width, height = src.width, src.height
        profile = src.profile.copy()
        profile.update(compress=compress)

        xs = gen_starts(width, tile_size, stride)
        ys = gen_starts(height, tile_size, stride)

        total = len(xs) * len(ys)
        with tqdm(total=total, desc=f"Cropping {tif_path.stem}", leave=False) as pbar:
            for y0 in ys:
                for x0 in xs:
                    w_eff = min(tile_size, width - x0)
                    h_eff = min(tile_size, height - y0)
                    window = Window(x0, y0, w_eff, h_eff)
                    data = src.read(window=window)
                    transform = src.window_transform(window)

                    tile_profile = profile.copy()
                    tile_profile.update(width=w_eff, height=h_eff, transform=transform)

                    out_name = f"{tif_path.stem}_x{x0}_y{y0}_w{w_eff}_h{h_eff}.tif"
                    out_path = city_out_dir / out_name
                    with rasterio.open(out_path, "w", **tile_profile) as dst:
                        dst.write(data)
                    pbar.update(1)

    return city_out_dir


def batch_crop_tifs(
    in_dir: str | Path,
    out_dir: str | Path,
    tile_size: int = 512,
    stride: int = 256,
    skip_existing: bool = True,
) -> list[Path]:
    tifs = list_tifs(in_dir)
    if not tifs:
        raise FileNotFoundError(f"No GeoTIFF files found in {in_dir}")

    out_dirs = []
    for tif in tqdm(tifs, desc="Batch cropping"):
        expected_dir = Path(out_dir) / tif.stem
        if skip_existing and expected_dir.exists() and any(expected_dir.glob("*.tif")):
            out_dirs.append(expected_dir)
            continue
        out_dirs.append(crop_tif_to_tiles(tif, out_dir, tile_size, stride))
    return out_dirs
