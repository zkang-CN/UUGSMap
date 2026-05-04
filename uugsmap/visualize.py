from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio


def plot_svim_histogram(index_tif, ovss_tif, out_png, threshold=None, band_index=1, value_range=(-1, 1)):
    with rasterio.open(index_tif) as src_idx, rasterio.open(ovss_tif) as src_ovss:
        index = src_idx.read(band_index).astype(np.float32)
        ovss = src_ovss.read(1)
    valid = np.isfinite(index) & (index >= value_range[0]) & (index <= value_range[1])
    fg = index[(ovss == 1) & valid]
    bg = index[(ovss == 0) & valid]

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.hist(bg, bins=80, alpha=0.55, density=True, label="OVSS background")
    plt.hist(fg, bins=80, alpha=0.55, density=True, label="OVSS foreground")
    if threshold is not None:
        plt.axvline(threshold, linestyle="--", linewidth=1.5, label=f"threshold={threshold:.4f}")
    plt.xlabel("Vegetation index")
    plt.ylabel("Density")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    return out_png
