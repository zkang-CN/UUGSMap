from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, jaccard_score, precision_score, recall_score


def evaluate_points(
    pred_tif: str | Path,
    points_path: str | Path,
    out_csv: str | Path | None = None,
    label_field: str = "classvalue",
    green_value: int = 1,
    pred_green_value: int = 1,
    nodata_value: int = 255,
) -> dict:
    """Evaluate a binary green-space raster with point samples."""
    pred_tif = Path(pred_tif)
    points_path = Path(points_path)

    with rasterio.open(pred_tif) as src:
        gdf = gpd.read_file(points_path)
        if gdf.crs is not None and src.crs is not None and gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)
        coords = [(geom.x, geom.y) for geom in gdf.geometry]
        pred_vals = np.array([v[0] for v in src.sample(coords)])

    if label_field not in gdf.columns:
        raise KeyError(f"Label field '{label_field}' not found. Available fields: {list(gdf.columns)}")

    y_true = (gdf[label_field].fillna(0).astype(int).values == green_value).astype(np.uint8)
    valid = pred_vals != nodata_value
    y_pred = (pred_vals[valid] == pred_green_value).astype(np.uint8)
    y_true = y_true[valid]

    if y_true.size == 0:
        raise ValueError("No valid points remained after excluding nodata samples.")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "n_valid": int(y_true.size),
        "OA": float(accuracy_score(y_true, y_pred)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "IoU": float(jaccard_score(y_true, y_pred, zero_division=0)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([metrics]).to_csv(out_csv, index=False)
    return metrics
