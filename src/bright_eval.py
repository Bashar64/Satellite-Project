"""Score raw ChangeOS outputs per building, damaged vs not, on BRIGHT Turkey and on xBD in exactly the same way.

Two ways to decide what a building is:
  model    the model's own building map (probability > threshold); a building it misses counts as "not damaged".
           Same rule as the xBD reference in notebook 02.
  given    the expert outlines; the model's damage map is read inside each outline even where it saw no building.
           Tests only the damage judgement.
Damage classes are compared on BRIGHT's scale: ChangeOS no-damage -> intact, minor + major -> damaged,
destroyed -> destroyed. "Damaged" in the binary score = damaged + destroyed.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from tqdm.auto import tqdm

from building_eval import binary_scores, bootstrap_binary_f1, footprint_predictions, xbd_buildings
from xbd import RawPredictionStore, list_pairs, read_targets

XBD_TO_BRIGHT = np.array([0, 1, 2, 2, 3])            # index = ChangeOS / xBD class 0-4
BRIGHT_NAMES = {1: "intact", 2: "damaged", 3: "destroyed"}


def bright_buildings(data_dir: Path, stem: str) -> tuple[list, list, str]:
    """Footprints (pixel polygons) and classes 1-3 of one BRIGHT tile. Uses the expert instance polygons when the
    tile has them, otherwise each connected blob of the label raster is one building."""
    inst = Path(data_dir) / "instances" / f"{stem}.json"
    polys, classes = [], []
    if inst.exists():
        d = json.load(open(inst, encoding="utf-8-sig"))
        for a in d["annotations"]:
            seg = a["segmentation"]
            seg = json.loads(seg) if isinstance(seg, str) else seg
            for ring in seg:
                pts = np.asarray(ring, float).reshape(-1, 2)
                if len(pts) >= 3:
                    polys.append(Polygon(pts))
                    classes.append(int(a["category_id"]))
        return polys, classes, "instances"
    _, t = read_targets(data_dir, stem)
    for k in (1, 2, 3):
        cnts, _ = cv2.findContours((t == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if len(c) >= 3 and cv2.contourArea(c) >= 4:
                polys.append(Polygon(c[:, 0, :].astype(float)))
                classes.append(k)
    return polys, classes, "components"


def building_table(raw: RawPredictionStore, stems: list[str], footprints, threshold: float, group: dict) -> pd.DataFrame:
    """One row per building: true class and predicted class (BRIGHT scale) in both modes.
    footprints(stem) -> (polygons, classes on the BRIGHT scale, source)."""
    rows = []
    for s in tqdm(stems, desc="buildings", mininterval=5):
        polys, gt, source = footprints(s)
        if not polys:
            continue
        prob, dmg_raw = raw.read(s)
        loc = (prob > threshold * 255 - 0.5).astype(np.uint8)
        model = footprint_predictions(polys, dmg_raw * loc)
        given = footprint_predictions(polys, dmg_raw)
        rows.append(pd.DataFrame({"image": s, "group": group.get(s, ""), "source": source, "area_px": model.area_px,
                                  "true": gt, "pred_model": XBD_TO_BRIGHT[model.pred_class],
                                  "pred_given": XBD_TO_BRIGHT[given.pred_class]}))
    return pd.concat(rows, ignore_index=True)


def loc_f1(raw: RawPredictionStore, data_dir: Path, stems: list[str], threshold: float) -> float:
    """Pixel localization F1 (building vs not), as in the xView2 metric."""
    tp = fp = fn = 0
    for s in stems:
        prob, _ = raw.read(s)
        p = prob > threshold * 255 - 0.5
        t = read_targets(data_dir, s)[0] > 0
        tp, fp, fn = tp + int((p & t).sum()), fp + int((p & ~t).sum()), fn + int((~p & t).sum())
    return 2 * tp / (2 * tp + fp + fn)


def scores(b: pd.DataFrame, mode: str, n_boot: int) -> pd.Series:
    t = pd.DataFrame({"image": b.image, "gt_damaged": b["true"] >= 2, "pred_damaged": b[f"pred_{mode}"] >= 2,
                      "detected": b[f"pred_{mode}"] > 0})
    s = binary_scores(t)
    lo, hi = bootstrap_binary_f1(t, n_boot=n_boot) if n_boot else (np.nan, np.nan)
    return pd.concat([s, pd.Series({"f1_ci_low": lo, "f1_ci_high": hi})])


def confusion(b: pd.DataFrame, mode: str) -> pd.DataFrame:
    names = {0: "missed", **BRIGHT_NAMES}
    c = pd.crosstab(b["true"].map(BRIGHT_NAMES), b[f"pred_{mode}"].map(names), normalize="index")
    return c.reindex(index=list(BRIGHT_NAMES.values()), columns=list(names.values()), fill_value=0)


def score_run(raw: RawPredictionStore, data_dir: Path, tiles: pd.DataFrame, threshold: float, n_boot: int,
              xbd_raw: RawPredictionStore | None = None, xbd_dir: Path | None = None, out_dir: Path | None = None):
    """Results table: one row per (data set, mode). tiles: indexed by stem, with a 'city' column."""
    stems = [s for s in tiles.index if raw.has(s)]
    sets = {}
    b = building_table(raw, stems, lambda s: bright_buildings(data_dir, s), threshold, tiles.city.to_dict())
    for city in sorted(b.group.unique()):
        sets[city] = (b[b.group == city], [s for s in stems if tiles.city[s] == city], raw, data_dir)
    if xbd_raw is not None:
        xs = [s for s in list_pairs(xbd_dir) if xbd_raw.has(s)]

        def xfp(s):
            _, polys, cls, _ = xbd_buildings(xbd_dir, s)
            return polys, [int(XBD_TO_BRIGHT[c]) for c in cls], "xbd"

        bx = building_table(xbd_raw, xs, xfp, threshold, {s: "xbd-hold" for s in xs})
        sets["xbd-hold"] = (bx, xs, xbd_raw, xbd_dir)
        mx = [s for s in xs if s.startswith("mexico-earthquake")]
        sets["xbd mexico-earthquake"] = (bx[bx.image.isin(mx)], mx, xbd_raw, xbd_dir)

    rows, confs = [], {}
    for name, (bt, st, store, d) in sets.items():
        lf = loc_f1(store, d, st, threshold)
        for mode in ("model", "given"):
            rows.append({"data": name, "footprints": mode, "tiles": len(st), "loc_f1_pixel": lf,
                         **scores(bt, mode, n_boot).to_dict()})
            confs[(name, mode)] = confusion(bt, mode)
        if out_dir is not None:
            bt.to_csv(Path(out_dir) / f"buildings_{name.replace(' ', '_')}.csv", index=False)
    res = pd.DataFrame(rows).set_index(["data", "footprints"])
    if out_dir is not None:
        res.to_csv(Path(out_dir) / "results.csv")
        pd.concat(confs, names=["data", "footprints", "true"]).to_csv(Path(out_dir) / "confusion_buildings.csv")
    return res.round(3)
