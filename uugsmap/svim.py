from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi


def _safe_stats(x: np.ndarray) -> tuple[float, float, int]:
    x = x[np.isfinite(x)]
    if x.size < 2:
        raise ValueError("Not enough valid samples to estimate statistics.")
    return float(np.mean(x)), float(np.std(x, ddof=1) + 1e-8), int(x.size)


def gaussian_intersection_threshold(
    foreground: np.ndarray,
    background: np.ndarray,
    use_priors: bool = True,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> dict:
    """Estimate the threshold where foreground/background Gaussian densities intersect."""
    fg = foreground[np.isfinite(foreground)]
    bg = background[np.isfinite(background)]
    fg = fg[(fg >= value_range[0]) & (fg <= value_range[1])]
    bg = bg[(bg >= value_range[0]) & (bg <= value_range[1])]

    mu1, sig1, n1 = _safe_stats(fg)
    mu0, sig0, n0 = _safe_stats(bg)
    if mu1 < mu0:
        # Keep class 1 as the higher-index vegetation-like distribution.
        mu1, mu0 = mu0, mu1
        sig1, sig0 = sig0, sig1
        n1, n0 = n0, n1

    pi1 = n1 / (n1 + n0) if use_priors else 0.5
    pi0 = n0 / (n1 + n0) if use_priors else 0.5

    # Solve: pi1/sig1 * exp(-(x-mu1)^2/(2sig1^2)) = pi0/sig0 * exp(-(x-mu0)^2/(2sig0^2))
    a = 1.0 / (2 * sig0**2) - 1.0 / (2 * sig1**2)
    b = mu1 / (sig1**2) - mu0 / (sig0**2)
    c = (mu0**2) / (2 * sig0**2) - (mu1**2) / (2 * sig1**2) + math.log((pi0 * sig1) / (pi1 * sig0))

    candidates: list[float] = []
    if abs(a) < 1e-12:
        if abs(b) > 1e-12:
            candidates.append(-c / b)
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            candidates.extend([(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)])

    lo, hi = min(mu0, mu1), max(mu0, mu1)
    between = [x for x in candidates if lo <= x <= hi and value_range[0] <= x <= value_range[1]]
    if between:
        threshold = float(between[0])
        rule = "gaussian_intersection"
    else:
        # Robust fallback when Gaussian curves do not intersect between class means.
        threshold = float((mu0 + mu1) / 2)
        rule = "mean_midpoint_fallback"

    return {
        "threshold": threshold,
        "rule": rule,
        "mu_foreground": mu1,
        "sigma_foreground": sig1,
        "n_foreground": n1,
        "mu_background": mu0,
        "sigma_background": sig0,
        "n_background": n0,
        "prior_foreground": pi1,
        "prior_background": pi0,
    }


def run_svim_single(
    index_tif: str | Path,
    ovss_tif: str | Path,
    out_tif: str | Path,
    band_index: int = 1,
    value_range: tuple[float, float] = (-1.0, 1.0),
    ovss_green_value: int = 1,
    ovss_background_value: int = 0,
    green_value: int = 1,
    nongreen_value: int = 0,
    nodata_value: int = 255,
    min_region_size: int = 0,
    write_report: bool = True,
) -> dict:
    """Run Semantic-guided Vegetation Index Mapping for one city/image."""
    index_tif, ovss_tif, out_tif = Path(index_tif), Path(ovss_tif), Path(out_tif)
    out_tif.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(index_tif) as src_idx, rasterio.open(ovss_tif) as src_ovss:
        index = src_idx.read(band_index).astype(np.float32)
        ovss = src_ovss.read(1)
        if index.shape != ovss.shape:
            raise ValueError(f"Shape mismatch: index {index.shape}, ovss {ovss.shape}")
        profile = src_idx.profile.copy()
        idx_nodata = src_idx.nodata

    valid = np.isfinite(index) & (index >= value_range[0]) & (index <= value_range[1])
    if idx_nodata is not None:
        valid &= index != idx_nodata
    fg = index[(ovss == ovss_green_value) & valid]
    bg = index[(ovss == ovss_background_value) & valid]

    info = gaussian_intersection_threshold(fg, bg, value_range=value_range)
    threshold = info["threshold"]

    result = np.full(index.shape, nodata_value, dtype=np.uint8)
    result[valid] = nongreen_value
    result[valid & (index >= threshold)] = green_value

    if min_region_size and min_region_size > 1:
        mask = result == green_value
        labels, n = ndi.label(mask)
        sizes = np.bincount(labels.ravel())
        remove = sizes < min_region_size
        remove[0] = False
        result[remove[labels]] = nongreen_value

    profile.update(count=1, dtype="uint8", nodata=nodata_value, compress="lzw")
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(result, 1)

    info.update({"index_tif": str(index_tif), "ovss_tif": str(ovss_tif), "out_tif": str(out_tif)})
    if write_report:
        pd.DataFrame([info]).to_csv(out_tif.with_suffix(".threshold_summary.csv"), index=False)
    return info
