from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio


def spatial_intersection_fusion(
    true_ovss_tif: str | Path,
    false_ovss_tif: str | Path,
    out_tif: str | Path,
    green_value: int = 1,
    background_value: int = 0,
    nodata_value: int = 255,
) -> Path:
    """Fuse true- and false-color OVSS results by spatial intersection.

    Output is green only where both inputs are green. Nodata is assigned where
    either input is nodata.
    """
    true_ovss_tif = Path(true_ovss_tif)
    false_ovss_tif = Path(false_ovss_tif)
    out_tif = Path(out_tif)
    out_tif.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(true_ovss_tif) as src_true, rasterio.open(false_ovss_tif) as src_false:
        if (src_true.width, src_true.height) != (src_false.width, src_false.height):
            raise ValueError("Input rasters must have the same width and height.")
        if src_true.transform != src_false.transform:
            raise ValueError("Input rasters must have the same geotransform.")
        true_arr = src_true.read(1)
        false_arr = src_false.read(1)
        profile = src_true.profile.copy()

    out = np.full(true_arr.shape, background_value, dtype=np.uint8)
    nodata_mask = (true_arr == nodata_value) | (false_arr == nodata_value)
    green_mask = (true_arr == green_value) & (false_arr == green_value) & (~nodata_mask)
    out[green_mask] = green_value
    out[nodata_mask] = nodata_value

    profile.update(count=1, dtype="uint8", nodata=nodata_value, compress="lzw")
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(out, 1)
    return out_tif
