"""Build the dashboard's data files from the scored runs (configs/dashboard.yaml).

Writes to dashboard/public/data/:
  metrics.json        scores per town and model: F1 (+95% range), precision, recall, catch rates per damage class,
                      accuracy, confusion counts, paired F1 gains, xBD reference, training curves
  buildings.geojson   every scored building of the map towns: expert class, original-model and best-model class
  tiles.geojson       outline and counts of every scored tile
  tour.json           the map's guided stops: per town an overview, then its most damaged tiles
  examples.json       a few before/after tiles with building outlines in pixel coordinates
  examples/*.jpg      the before/after photos of those tiles
Usage: python src/export_dashboard.py [--config configs/dashboard.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from PIL import Image
from rasterio.warp import transform as warp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bright_eval import bright_buildings  # noqa: E402

CLASSES = ["missed", "intact", "damaged", "destroyed"]      # 0 = model saw no building there


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def f1(t, p):
    g, q = t >= 2, p >= 2
    return float(2 * (g & q).sum() / max(g.sum() + q.sum(), 1))


def paired_gain(a: pd.DataFrame, b: pd.DataFrame, n: int, seed: int):
    """F1(b) - F1(a) on the same buildings, tiles re-drawn n times: 95% range."""
    ga, gb = dict(tuple(a.groupby("image"))), dict(tuple(b.groupby("image")))
    imgs, rng, d = a.image.unique(), np.random.default_rng(seed), []
    for _ in range(n):
        s = rng.choice(imgs, len(imgs))
        x, y = pd.concat([ga[i] for i in s]), pd.concat([gb[i] for i in s])
        d.append(f1(y["true"], y.pred_model) - f1(x["true"], x.pred_model))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def load_run(cfg, run, town):
    for d in cfg["runs"][run]["dirs"]:
        d = resolve(d)
        if (d / f"buildings_{town}.csv").exists():
            b = pd.read_csv(d / f"buildings_{town}.csv")
            r = pd.read_csv(d / "results.csv").set_index(["data", "footprints"]).loc[(town, "model")]
            return b, r
    return None, None


def run_stats(b: pd.DataFrame, r: pd.Series) -> dict:
    t, p = b["true"].to_numpy(), b.pred_model.to_numpy()
    conf = {CLASSES[k]: [int(((t == k) & (p == j)).sum()) for j in range(4)] for k in (1, 2, 3)}
    gd, pdm = t >= 2, p >= 2
    return {"f1": round(float(r.f1), 4), "f1_low": round(float(r.f1_ci_low), 4), "f1_high": round(float(r.f1_ci_high), 4),
            "precision": round(float((gd & pdm).sum() / max(pdm.sum(), 1)), 4),
            "recall": round(float((gd & pdm).sum() / gd.sum()), 4),
            "accuracy": round(float((gd == pdm).mean()), 4),
            "catch_damaged": round(float((p[t == 2] >= 2).mean()), 4),
            "catch_destroyed": round(float((p[t == 3] >= 2).mean()), 4),
            "destroyed_as_destroyed": round(float((p[t == 3] == 3).mean()), 4),
            "false_alarm": round(float((p[t == 1] >= 2).mean()), 4),
            "detected": round(float((p > 0).mean()), 4),
            "loc_f1": round(float(r.loc_f1_pixel), 4), "confusion": conf}


def to_lonlat(src, pts):
    """Pixel (col, row) points of one tile -> lon/lat."""
    xs, ys = rasterio.transform.xy(src.transform, pts[:, 1], pts[:, 0], offset="ul")
    lon, lat = warp(src.crs, "EPSG:4326", np.atleast_1d(xs), np.atleast_1d(ys))
    return np.round(np.c_[lon, lat], 6)


COUNTS = ["buildings", "damaged", "destroyed", "found_base", "found_best", "false_base", "false_best"]


def tour_stops(pt: pd.DataFrame, cfg: dict) -> list[dict]:
    """The map's guided tour: per town an overview, then its most damaged tiles (spread at least min_gap_m apart)."""
    stops = []
    for town, n in cfg["stops"].items():
        t = pt[pt.town == town]
        b = np.array(t.bounds.tolist())
        stops.append({"kind": "overview", "town": town, "tiles": len(t),
                      "bounds": [b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()],
                      **{c: int(t[c].sum()) for c in COUNTS}})
        chosen = []
        for row in t.sort_values("damaged", ascending=False).itertuples():
            cx, cy = (row.bounds[0] + row.bounds[2]) / 2, (row.bounds[1] + row.bounds[3]) / 2
            far = all(np.hypot((cx - x) * 111320 * np.cos(np.radians(cy)), (cy - y) * 110540) >= cfg["min_gap_m"]
                      for x, y in chosen)
            if far and row.damaged > 0:
                chosen.append((cx, cy))
                stops.append({"kind": "area", "town": town, "stem": row.stem, "bounds": row.bounds,
                              "date": row.date, "off_nadir": row.off_nadir,
                              **{c: int(getattr(row, c)) for c in COUNTS}})
            if len(chosen) == n:
                break
    return stops


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/dashboard.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config, encoding="utf-8"))
    data, out = resolve(cfg["data_dir"]), resolve(cfg["out_dir"])
    (out / "examples").mkdir(parents=True, exist_ok=True)
    tiles = pd.read_csv(resolve(cfg["tiles"])).set_index("stem")
    best, n_boot, seed = cfg["best"], cfg["bootstrap"], cfg["seed"]

    # 1. scores
    metrics = {"runs": {k: v["label"] for k, v in cfg["runs"].items()}, "best": best, "towns": {}, "gains": []}
    tables = {}
    for town, info in cfg["towns"].items():
        entry = {**info, "runs": {}}
        for run in cfg["runs"]:
            b, r = load_run(cfg, run, town)
            if b is None:
                continue
            tables[(town, run)] = b
            entry["runs"][run] = run_stats(b, r)
        b = tables[(town, "base")]
        entry.update(buildings=int(len(b)), tiles=int(b.image.nunique()),
                     counts={CLASSES[k]: int((b["true"] == k).sum()) for k in (1, 2, 3)},
                     always_intact_accuracy=round(float((b["true"] < 2).mean()), 4))
        metrics["towns"][town] = entry
        runs = list(entry["runs"])
        for i, x in enumerate(runs):
            for y in runs[i + 1:]:
                lo, hi = paired_gain(tables[(town, x)], tables[(town, y)], n_boot, seed)
                metrics["gains"].append({"town": town, "from": x, "to": y, "low": lo, "high": hi,
                                         "gain": round(entry["runs"][y]["f1"] - entry["runs"][x]["f1"], 4)})
        print(town, {k: v["f1"] for k, v in entry["runs"].items()})
    x = pd.read_csv(resolve(cfg["xbd_reference"]) / "results.csv").set_index(["data", "footprints"]).loc[("xbd-hold", "model")]
    metrics["xbd"] = {"f1": round(float(x.f1), 4), "f1_low": round(float(x.f1_ci_low), 4),
                      "f1_high": round(float(x.f1_ci_high), 4), "buildings": int(x.buildings),
                      "precision": round(float(x.precision), 4), "recall": round(float(x.recall), 4)}
    metrics["training"] = {}
    for run, p in cfg["training_logs"].items():
        log = pd.read_csv(resolve(p))
        log = log[log.it % 100 == 0]
        metrics["training"][run] = [{"it": int(a), "loss": round(float(c), 4)} for a, c in zip(log.it, log.total)]

    # 2. buildings and tiles on the map
    feats, tile_feats, per_tile = [], [], []
    for town in cfg["map_towns"]:
        b0, b1 = tables[(town, "base")], tables[(town, best)]
        for stem, rows in b0.groupby("image", sort=False):
            polys, gt, _ = bright_buildings(data, stem)
            r1 = b1[b1.image == stem]
            assert len(polys) == len(rows) == len(r1) and list(rows["true"]) == list(gt), stem
            with rasterio.open(data / "images" / f"{stem}_pre_disaster.tif") as src:
                for poly, t, pb, pf in zip(polys, gt, rows.pred_model, r1.pred_model):
                    if cfg.get("map_damage_only") and max(t, pb, pf) < 2:
                        continue        # intact everywhere: not drawn
                    ring = to_lonlat(src, np.asarray(poly.simplify(0.75).exterior.coords))
                    feats.append({"type": "Feature", "properties": {"town": town, "t": int(t), "b": int(pb), "f": int(pf)},
                                  "geometry": {"type": "Polygon", "coordinates": [ring.tolist()]}})
                h, w = src.height, src.width
                corners = to_lonlat(src, np.array([[0, 0], [w, 0], [w, h], [0, h], [0, 0]], float))
            t1, p0, p1 = r1["true"].to_numpy(), rows.pred_model.to_numpy(), r1.pred_model.to_numpy()
            stats = {"stem": stem, "town": town, "buildings": len(rows), "damaged": int((t1 >= 2).sum()),
                     "destroyed": int((t1 == 3).sum()),
                     "found_base": int(((t1 >= 2) & (p0 >= 2)).sum()), "found_best": int(((t1 >= 2) & (p1 >= 2)).sum()),
                     "false_base": int(((t1 < 2) & (p0 >= 2)).sum()), "false_best": int(((t1 < 2) & (p1 >= 2)).sum()),
                     "bounds": [float(corners[:, 0].min()), float(corners[:, 1].min()),
                                float(corners[:, 0].max()), float(corners[:, 1].max())],
                     "off_nadir": float(tiles.post_off_nadir[stem]), "date": str(tiles.post_date[stem])}
            per_tile.append(stats)
            tile_feats.append({"type": "Feature", "properties": stats,
                               "geometry": {"type": "Polygon", "coordinates": [corners.tolist()]}})
    json.dump({"type": "FeatureCollection", "features": feats}, open(out / "buildings.geojson", "w"), separators=(",", ":"))
    json.dump({"type": "FeatureCollection", "features": tile_feats}, open(out / "tiles.geojson", "w"), separators=(",", ":"))
    metrics["map_towns"] = {t: [round(float(v), 5) for v in (tiles[tiles.city == t].lon.mean(), tiles[tiles.city == t].lat.mean())]
                            for t in cfg["map_towns"]}
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    print(f"map: {len(feats)} buildings, {len(tile_feats)} tiles")
    json.dump(tour_stops(pd.DataFrame(per_tile), cfg["tour"]), open(out / "tour.json", "w"), indent=1)

    # 3. before/after examples: tiles where the best model finds the most damage the original model missed
    ex = cfg["examples"]
    pt = pd.DataFrame(per_tile)
    pt = pt[pt.town.isin(ex["towns"]) & (pt.damaged >= ex["min_damaged"])]
    pt = pt.assign(gain=pt.found_best - pt.found_base - pt.false_best).sort_values("gain", ascending=False)
    examples, size = [], cfg["image_size"]
    for row in pt.head(ex["n"]).itertuples():
        stem = row.stem
        polys, gt, _ = bright_buildings(data, stem)
        rb, rf = tables[(row.town, "base")], tables[(row.town, best)]
        rb, rf = rb[rb.image == stem], rf[rf.image == stem]
        for when in ("pre", "post"):
            with rasterio.open(data / "images" / f"{stem}_{when}_disaster.tif") as src:
                img = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                scale = size / src.width
            Image.fromarray(img).resize((size, size), Image.LANCZOS).save(out / "examples" / f"{stem}_{when}.jpg", quality=84)
        blds = [{"t": int(t), "b": int(pb), "f": int(pf),
                 "pts": np.round(np.asarray(p.simplify(0.75).exterior.coords) * scale, 1).tolist()}
                for p, t, pb, pf in zip(polys, gt, rb.pred_model, rf.pred_model)]
        examples.append({"stem": stem, "town": row.town, "size": size, "date": row.date, "off_nadir": row.off_nadir,
                         "damaged": int(row.damaged), "found_base": int(row.found_base), "found_best": int(row.found_best),
                         "buildings": blds})
        print("example", stem, f"damaged {row.damaged}: original found {row.found_base}, best found {row.found_best}")
    json.dump(examples, open(out / "examples.json", "w"), separators=(",", ":"))


if __name__ == "__main__":
    main()
