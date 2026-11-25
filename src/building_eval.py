"""Score predictions per building (one label per footprint), the way the Syria labels work.

The official xView2 metric counts pixels. UNOSAT gives one label per building and only "damaged / not damaged",
so to compare like with like we also score per building on xBD:
  - each footprint gets the majority predicted class over its pixels that the model marked as building
  - a footprint with no predicted-building pixels is "missed" (predicted class 0)
  - binary: damaged = minor + major + destroyed (classes 2-4), not damaged = no-damage (class 1)

`footprint_predictions` takes footprints already in pixel coordinates, so the same code scores Syria
(geo footprints -> pixel coords via the raster transform) and xBD (pixel polygons in the label JSON).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from shapely import wkt
from tqdm.auto import tqdm

from xbd import PredictionStore, disaster_of

SUBTYPE_TO_CLASS = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4}


def footprint_predictions(polygons_px: list, dmg_pred: np.ndarray) -> pd.DataFrame:
    """polygons_px: shapely polygons in pixel (col, row) coords. dmg_pred: HxW 0-4 (0 = not a building).
    Returns one row per polygon: area_px, px_detected (fraction predicted as building), pred_class (0-4)."""
    h, w = dmg_pred.shape
    ids = np.zeros((h, w), np.int32)
    for i, poly in enumerate(polygons_px, start=1):        # later polygons win where footprints overlap
        rings = [np.round(np.asarray(poly.exterior.coords)).astype(np.int32)]
        cv2.fillPoly(ids, rings, i)
    n = len(polygons_px) + 1
    counts = np.bincount(ids.ravel().astype(np.int64) * 5 + dmg_pred.ravel(), minlength=n * 5).reshape(n, 5)[1:]
    area = counts.sum(1)
    detected = counts[:, 1:].sum(1)
    pred = np.where(detected > 0, counts[:, 1:].argmax(1) + 1, 0)
    return pd.DataFrame({"area_px": area, "px_detected": np.divide(detected, area, out=np.zeros(len(area)), where=area > 0),
                         "pred_class": pred})


def xbd_buildings(data_dir: Path, stem: str) -> tuple[list, list, list, dict]:
    """Post-disaster footprints of one xBD pair: (uids, polygons, gt classes 1-4, image metadata). Skips un-classified."""
    d = json.load(open(Path(data_dir) / "labels" / f"{stem}_post_disaster.json", encoding="utf-8"))
    uids, polys, cls = [], [], []
    for f in d["features"]["xy"]:
        c = SUBTYPE_TO_CLASS.get(f["properties"].get("subtype"))
        if c is None:
            continue
        g = wkt.loads(f["wkt"])
        for p in getattr(g, "geoms", [g]):
            uids.append(f["properties"]["uid"])
            polys.append(p)
            cls.append(c)
    return uids, polys, cls, d["metadata"]


def xbd_building_table(store: PredictionStore, data_dir: Path, stems: list[str]) -> pd.DataFrame:
    """One row per xBD building with its true and predicted class plus the image's acquisition metadata."""
    frames = []
    for s in tqdm(stems, desc="buildings", mininterval=5):
        uids, polys, cls, meta = xbd_buildings(data_dir, s)
        if not polys:
            continue
        _, dmg = store.read(s)
        df = footprint_predictions(polys, dmg)
        df.insert(0, "image", s)
        df.insert(1, "disaster", disaster_of(s))
        df.insert(2, "uid", uids)
        df["gt_class"] = cls
        df["disaster_type"] = meta.get("disaster_type")
        df["off_nadir_deg"] = meta.get("off_nadir_angle")
        df["pan_gsd_m"] = meta.get("pan_resolution")
        df["sensor"] = meta.get("sensor")
        frames.append(df)
    t = pd.concat(frames, ignore_index=True)
    t["area_m2"] = t.area_px * t.pan_gsd_m ** 2   # approximate: xBD tiles are near the pan resolution
    t["gt_damaged"] = t.gt_class >= 2
    t["pred_damaged"] = t.pred_class >= 2          # missed buildings (0) count as "not damaged"
    t["detected"] = t.pred_class > 0
    return t


def binary_scores(t: pd.DataFrame) -> pd.Series:
    """Damaged-vs-not per building: precision, recall, F1 of the 'damaged' class, plus detection rate."""
    tp = int((t.gt_damaged & t.pred_damaged).sum())
    fp = int((~t.gt_damaged & t.pred_damaged).sum())
    fn = int((t.gt_damaged & ~t.pred_damaged).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * p * r / (p + r) if p + r and not np.isnan(p + r) else np.nan
    return pd.Series({"buildings": len(t), "damaged": int(t.gt_damaged.sum()), "detected": t.detected.mean(),
                      "precision": p, "recall": r, "f1": f1})


def bootstrap_binary_f1(t: pd.DataFrame, n_boot: int = 1000, seed: int = 0, group: str = "image") -> tuple[float, float]:
    """95% CI for building-level F1, resampling whole images (buildings in one image are not independent)."""
    agg = t.groupby(group).apply(lambda g: pd.Series({
        "tp": (g.gt_damaged & g.pred_damaged).sum(), "fp": (~g.gt_damaged & g.pred_damaged).sum(),
        "fn": (g.gt_damaged & ~g.pred_damaged).sum()}), include_groups=False).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), (n_boot, len(agg)))
    tp, fp, fn = (agg[idx, k].sum(1) for k in range(3))
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.full(n_boot, np.nan), where=(2 * tp + fp + fn) > 0)
    return tuple(np.nanpercentile(f1, [2.5, 97.5]))
