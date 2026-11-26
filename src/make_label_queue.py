"""Build the list of Syria buildings to label by hand (configs/syria_labeling.yaml -> queue.csv).

For each town:
  1. take the footprints (OSM or Microsoft) that are fully inside both a pre- and a post-event image
  2. attach each UNOSAT damage point to the nearest footprint within `unosat_match_m`
  3. keep every footprint with a UNOSAT point + a random sample of the others
The rows are shuffled so damaged and undamaged buildings are mixed, and the UNOSAT flag is stored but not
shown in the labeling tool.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from syria import CRS, TownImagery  # noqa: E402


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def town_queue(cfg: dict, town: str, tcfg: dict) -> pd.DataFrame:
    data = resolve(cfg["data_dir"])
    img = TownImagery(data, town, tcfg["pre"], tcfg["post"])
    fp = gpd.read_file(data / f"footprints/buildings_{tcfg['footprints']}.gpkg")
    fp = fp[fp.town == town].to_crs(CRS).reset_index(drop=True)
    id_col = "osm_id" if tcfg["footprints"] == "osm" else None
    fp["building_id"] = [f"{tcfg['footprints']}:{v}" for v in (fp[id_col] if id_col else fp.index)]
    fp = fp[fp.area >= cfg["min_area_m2"]]
    fp = fp[img.covered(fp.geometry)].copy()

    pts = gpd.read_file(data / "towns.gpkg", layer="damage_points")
    pts = pts[pts.town == town].to_crs(CRS)
    hit = gpd.sjoin_nearest(pts, fp[["building_id", "geometry"]], max_distance=cfg["unosat_match_m"], distance_col="d")
    hit = hit.sort_values("d").drop_duplicates("index_right")          # one point per footprint (the closest)
    fp["unosat"] = fp.index.map(hit.set_index("index_right").damage).fillna("")
    n_pts_in_imagery = int(img.covered(pts.geometry).sum())

    flagged = fp[fp.unosat != ""]
    others = fp[fp.unosat == ""]
    sample = others.sample(min(tcfg["random_undamaged"], len(others)), random_state=cfg["seed"])
    q = pd.concat([flagged, sample])
    q["show_outline"] = True
    # sampling weight = how many buildings of the town each labeled building stands for
    # (all flagged buildings are labeled -> 1; the random ones stand in for every unflagged building)
    q["weight"] = 1.0
    q.loc[sample.index, "weight"] = len(others) / max(len(sample), 1)

    # UNOSAT points with no footprint nearby (new blocks, camp shelters, ...): label "the building under the
    # crosshair". An equal number of random buildings is shown the same way, so "no outline" doesn't give away
    # "UNOSAT says damaged".
    lonely = pts[img.covered(pts.geometry) & ~pts.index.isin(hit.index)]
    point_rows = gpd.GeoDataFrame({"building_id": [f"unosat:{town}:{i}" for i in lonely.index], "unosat": lonely.damage.values,
                                   "show_outline": False, "weight": 1.0}, geometry=lonely.geometry.values, crs=CRS)
    decoys = q[q.unosat == ""].sample(min(len(lonely), int((q.unosat == "").sum())), random_state=cfg["seed"] + 1).index
    q.loc[decoys, "show_outline"] = False
    q = pd.concat([q, point_rows])
    print(f"{town}: {len(fp):,} footprints with before+after images | UNOSAT points in imagery {n_pts_in_imagery}: "
          f"{len(flagged)} on a footprint, {len(lonely)} without | queue {len(q)}")
    c = q.geometry.centroid
    return pd.DataFrame({"building_id": q.building_id, "town": town, "footprints": tcfg["footprints"],
                         "area_m2": q.area.round(1), "cx": c.x.round(2), "cy": c.y.round(2),
                         "lon": c.to_crs(4326).x.round(6), "lat": c.to_crs(4326).y.round(6),
                         "wkt_utm": q.geometry.to_wkt(rounding_precision=2), "show_outline": q.show_outline,
                         "unosat": q.unosat, "weight": q.weight.round(3)})


def add_repeats(q: pd.DataFrame, n: int, min_gap: int, seed: int) -> pd.DataFrame:
    """Show `n` buildings a second time, at least `min_gap` items after the first time, to measure how consistent
    the labeler is. Half are UNOSAT-flagged buildings, half random others. Repeats get weight 0 (not counted twice)."""
    rng = np.random.default_rng(seed)
    pool = q[q.order < len(q) - min_gap]
    flagged, others = pool[pool.unosat.fillna("") != ""], pool[pool.unosat.fillna("") == ""]
    k = min(n // 2, len(flagged))
    pick = pd.concat([flagged.sample(k, random_state=seed), others.sample(n - k, random_state=seed)])
    rep = pick.copy()
    rep["item_id"] = rep.building_id + "#repeat"
    rep["weight"] = 0.0
    # place each repeat at a random position after original + min_gap
    rep["order"] = [o + min_gap + rng.uniform(0, len(q) - o - min_gap) for o in pick.order]
    out = pd.concat([q, rep]).sort_values("order").reset_index(drop=True)
    out["order"] = range(len(out))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/syria_labeling.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config, encoding="utf-8"))
    q = pd.concat([town_queue(cfg, t, tc) for t, tc in cfg["towns"].items()], ignore_index=True)
    q = q.sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)       # mix towns and classes
    q.insert(0, "order", range(len(q)))
    q.insert(1, "item_id", q.building_id)
    q = add_repeats(q, cfg["repeats"], cfg["repeat_min_gap"], cfg["seed"])
    out = resolve(cfg["queue"])
    out.parent.mkdir(parents=True, exist_ok=True)
    q.to_csv(out, index=False)
    print(f"{len(q)} items ({q.item_id.str.endswith('#repeat').sum()} repeats) -> {out}")


if __name__ == "__main__":
    main()
