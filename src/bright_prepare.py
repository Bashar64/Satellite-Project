"""Prepare BRIGHT Turkey as before/after optical pairs in the xBD folder layout (configs/bright_data.yaml).

BRIGHT gives an optical PRE image and expert damage labels per 1024x1024 tile, but its POST image is radar (SAR).
ChangeOS needs optical before AND after, so the post image is cut from Maxar Open Data for exactly the same tile
grid, using the best covering acquisition, and shifted onto the pre image.

Steps (each resumable, skips what exists):
  labels   targets/<stem>_pre_disaster_target.png (0/1), <stem>_post_disaster_target.png (0 bg, 1 intact,
           2 damaged, 3 destroyed) + instances/<stem>.json (per-building polygons, train/val tiles only)
  pre      images/<stem>_pre_disaster.tif   (BRIGHT optical, read straight out of the remote zip)
  catalog  maxar_items.csv: every ARD tile of the Maxar Turkey collection (date, angle, cloud, url, footprint)
  identify pre_meta/<stem>.json: which Maxar acquisition BRIGHT's pre image is (pixel correlation ~1.0)
  post     images/<stem>_post_disaster.tif  + post_meta/<stem>.json (chosen acquisition, shift, quality).
           The post acquisition is the one viewed from the most similar direction as the pre image, so tall
           buildings lean the same way in both (align.parallax); snowy images are skipped when possible.
  index    tiles.csv: one row per tile (city, label counts, post image choice and quality)

Usage: python src/bright_prepare.py [--steps labels pre catalog identify post index] [--limit N]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import cv2
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely import wkt
from shapely.geometry import box, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import apply_shift, coarse_shift, parallax, sharpness, whiteness  # noqa: E402

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def get_json(url: str) -> dict:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def stem_of(member: str) -> str:
    """'target/turkey-earthquake_00000262_building_damage.tif' -> 'turkey-earthquake_00000262'"""
    name = Path(member).name
    return "_".join(name.split("_")[:2])


def raw_file(cfg, name: str) -> Path:
    from huggingface_hub import hf_hub_download
    raw = resolve(cfg["raw_dir"])
    p = raw / name
    if not p.exists():
        hf_hub_download(cfg["bright"]["repo"].split("/", 1)[1], name, repo_type="dataset", local_dir=raw)
    return p


# ---------- steps ----------
def step_labels(cfg, out: Path) -> None:
    ev = cfg["event"]
    (out / "targets").mkdir(parents=True, exist_ok=True)
    (out / "instances").mkdir(parents=True, exist_ok=True)
    (out / "geo").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw_file(cfg, cfg["bright"]["labels_zip"])) as z:
        members = [m for m in z.namelist() if Path(m).name.startswith(ev) and m.endswith(".tif")]
        for m in members:
            s = stem_of(m)
            if (out / "targets" / f"{s}_post_disaster_target.png").exists():
                continue
            tif = out / "geo" / f"{s}_target.tif"          # keep the georeferenced original
            tif.write_bytes(z.read(m))
            with rasterio.open(tif) as src:
                t = src.read(1)
            cv2.imwrite(str(out / "targets" / f"{s}_pre_disaster_target.png"), (t > 0).astype(np.uint8))
            cv2.imwrite(str(out / "targets" / f"{s}_post_disaster_target.png"), t.astype(np.uint8))
    with zipfile.ZipFile(raw_file(cfg, cfg["bright"]["instances_zip"])) as z:
        n = 0
        for m in z.namelist():
            if Path(m).name.startswith(ev) and m.endswith(".json"):
                (out / "instances" / f"{stem_of(m)}.json").write_bytes(z.read(m))
                n += 1
    print(f"   {len(members)} label tiles, {n} instance files")


def step_pre(cfg, out: Path, limit=None) -> None:
    from huggingface_hub import HfFileSystem
    ev = cfg["event"]
    (out / "images").mkdir(parents=True, exist_ok=True)
    f = HfFileSystem().open(f"{cfg['bright']['repo']}/{cfg['bright']['pre_zip']}", "rb", block_size=4 * 2 ** 20)
    z = zipfile.ZipFile(f)
    members = sorted(m for m in z.namelist() if Path(m).name.startswith(ev) and m.endswith(".tif"))[:limit]
    todo = [m for m in members if not (out / "images" / f"{stem_of(m)}_pre_disaster.tif").exists()]
    print(f"   {len(members) - len(todo)} of {len(members)} pre images already on disk")
    for i, m in enumerate(todo, 1):
        dst = out / "images" / f"{stem_of(m)}_pre_disaster.tif"
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(z.read(m))
        tmp.replace(dst)
        if i % 50 == 0 or i == len(todo):
            print(f"   pre {i}/{len(todo)}", flush=True)


def step_catalog(cfg, out: Path) -> None:
    dst = out / "maxar_items.csv"
    if dst.exists():
        print(f"   {dst.name} exists")
        return
    col = cfg["maxar"]["collection"]
    acqs = [urljoin(col, l["href"]) for l in get_json(col)["links"] if l["rel"] == "child"]

    def items(acq_url):
        c = get_json(acq_url)
        rows = []
        for l in c["links"]:
            if l["rel"] != "item":
                continue
            u = urljoin(acq_url, l["href"])
            it = get_json(u)
            p = it["properties"]
            rows.append({"acquisition": c["id"], "quadkey": p.get("quadkey"), "datetime": p["datetime"],
                         "date": p["datetime"][:10], "platform": p.get("platform"), "gsd": p.get("gsd"),
                         "off_nadir": p.get("view:off_nadir"), "azimuth": p.get("view:azimuth"),
                         "sun_elevation": p.get("view:sun_elevation"), "cloud_pct": p.get("tile:clouds_percent"),
                         "epsg": p.get("proj:epsg"), "visual_url": urljoin(u, it["assets"]["visual"]["href"]),
                         "wkt": shape(it["geometry"]).wkt})
        return rows

    with cf.ThreadPoolExecutor(16) as ex:
        rows = [r for rs in ex.map(items, acqs) for r in rs]
    pd.DataFrame(rows).to_csv(dst, index=False)
    print(f"   {len(rows)} Maxar ARD tiles from {len(acqs)} acquisitions")


def tile_grid(out: Path, stem: str):
    with rasterio.open(out / "geo" / f"{stem}_target.tif") as s:
        return s.crs, s.transform, s.width, s.height, s.profile


def read_acq(items: pd.DataFrame, crs, transform, w, h, factor: int = 1) -> np.ndarray:
    """Cut one acquisition's visual COGs onto the tile grid, optionally at 1/factor resolution.
    Several ARD tiles of the same acquisition may cover one BRIGHT tile. Returns (3, h, w) uint8, 0 = no data."""
    tr = transform * transform.scale(factor, factor)
    h, w = h // factor, w // factor
    dst = np.zeros((3, h, w), np.uint8)
    for url in items.visual_url:
        tmp = np.zeros((3, h, w), np.uint8)
        with rasterio.open("/vsicurl/" + url) as src:
            reproject(rasterio.band(src, [1, 2, 3]), tmp, src_transform=src.transform, src_crs=src.crs,
                      dst_transform=tr, dst_crs=crs, src_nodata=0, dst_nodata=0,
                      resampling=Resampling.cubic if factor == 1 else Resampling.average)
        fill = (dst.max(0) == 0) & (tmp.max(0) > 0)
        dst[:, fill] = tmp[:, fill]
    return dst


def load_catalog(out: Path) -> pd.DataFrame:
    cat = pd.read_csv(out / "maxar_items.csv")
    cat["geom"] = cat.wkt.apply(wkt.loads)
    return cat


def tile_ll(crs, transform, w, h):
    return box(*transform_bounds(crs, "EPSG:4326", *rasterio.transform.array_bounds(h, w, transform)))


def run_parallel(fn, todo, label, workers=6):
    done, t0 = 0, time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, s): s for s in todo}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception as e:                       # keep going; the tile is retried next run
                print(f"   {futs[f]}: {type(e).__name__}: {e}", flush=True)
            done += 1
            if done % 50 == 0 or done == len(todo):
                rate = (time.time() - t0) / done
                print(f"   {label} {done}/{len(todo)}  ({rate:.1f} s/tile, ~{rate * (len(todo) - done) / 60:.0f} min left)",
                      flush=True)


def step_identify(cfg, out: Path, limit=None) -> None:
    """Which pre-event Maxar acquisition is BRIGHT's pre image? Compare at 1/8 resolution; best correlation wins."""
    cat = load_catalog(out)
    pre_cat = cat[cat.date < cfg["event_date"]]
    meta_dir = out / "pre_meta"
    meta_dir.mkdir(exist_ok=True)
    stems = sorted(p.name.replace("_target.tif", "") for p in (out / "geo").glob("*_target.tif"))[:limit]
    todo = [s for s in stems if not (meta_dir / f"{s}.json").exists()]
    print(f"   {len(stems) - len(todo)} of {len(stems)} identified, {len(todo)} to go")
    f = 8

    def one(stem):
        crs, transform, w, h, _ = tile_grid(out, stem)
        ll = tile_ll(crs, transform, w, h)
        with rasterio.open(out / "images" / f"{stem}_pre_disaster.tif") as s:
            pre = cv2.resize(np.moveaxis(s.read([1, 2, 3]), 0, -1), (w // f, h // f), interpolation=cv2.INTER_AREA)
        best = {"stem": stem, "acquisition": None, "corr": -1.0}
        for acq, g in pre_cat[pre_cat.geom.apply(lambda x: x.intersects(ll))].groupby("acquisition"):
            img = np.moveaxis(read_acq(g, crs, transform, w, h, f), 0, -1)
            v = (img.max(2) > 0) & (pre.max(2) > 0)
            if v.mean() < 0.3:
                continue
            a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)[v] for x in (pre, img))
            r = float(np.corrcoef(a, b)[0, 1])
            if r > best["corr"]:
                best = {"stem": stem, "acquisition": acq, "corr": round(r, 4), "date": g.date.iloc[0],
                        "off_nadir": float(g.off_nadir.mean()), "azimuth": float(g.azimuth.mean())}
        (meta_dir / f"{stem}.json").write_text(json.dumps(best))

    run_parallel(one, todo, "identify")


def candidates(cat: pd.DataFrame, ll, cfg, pre_meta: dict) -> list:
    """Post-event acquisitions covering the tile, best first: smallest viewing-direction difference to the pre
    image (+ a penalty for late dates). Returns [(acquisition, items, score, parallax_difference)]."""
    m = cfg["maxar"]
    post = cat[(cat.date >= cfg["event_date"]) & (cat.cloud_pct.fillna(0) <= m["max_cloud_pct"])]
    post = post[post.geom.apply(lambda g: g.intersects(ll))]
    p_pre = parallax(pre_meta["off_nadir"], pre_meta["azimuth"]) if pre_meta.get("acquisition") else None
    out = []
    for acq, g in post.groupby("acquisition"):
        if unary_union(list(g.geom)).intersection(ll).area / ll.area < m["min_valid"]:
            continue
        p_post = parallax(g.off_nadir.mean(), g.azimuth.mean())
        d = float(np.hypot(*(p_post - p_pre))) if p_pre is not None else float(np.tan(np.radians(g.off_nadir.mean())))
        score = d + (m["late_penalty"] if g.date.iloc[0] > m["prefer_before"] else 0)
        out.append((acq, g, score, d))
    return sorted(out, key=lambda t: t[2])


def step_post(cfg, out: Path, limit=None) -> None:
    cat = load_catalog(out)
    meta_dir = out / "post_meta"
    meta_dir.mkdir(exist_ok=True)
    stems = sorted(p.name.replace("_target.tif", "") for p in (out / "geo").glob("*_target.tif"))[:limit]
    todo = [s for s in stems if not (meta_dir / f"{s}.json").exists()]
    print(f"   {len(stems) - len(todo)} of {len(stems)} tiles done, {len(todo)} to go")
    a = cfg["align"]

    def one(stem):
        crs, transform, w, h, prof = tile_grid(out, stem)
        ll = tile_ll(crs, transform, w, h)
        pm_path = out / "pre_meta" / f"{stem}.json"
        pre_meta = json.loads(pm_path.read_text()) if pm_path.exists() else {}
        with rasterio.open(out / "images" / f"{stem}_pre_disaster.tif") as s:
            pre = np.moveaxis(s.read([1, 2, 3]), 0, -1)
        res_m = abs(transform.a)
        meta, chosen, fallback = {"stem": stem, "status": "no_post_image"}, None, None
        for acq, g, score, pdiff in candidates(cat, ll, cfg, pre_meta)[:4]:
            post = read_acq(g, crs, transform, w, h)
            valid = float((post.max(0) > 0).mean())
            if valid < cfg["maxar"]["min_valid"]:
                continue
            post = np.moveaxis(post, 0, -1)
            snow = whiteness(post) - whiteness(pre)
            cand = (acq, g, pdiff, post, valid, snow)
            if snow > a["max_extra_white"]:
                fallback = fallback or cand                # keep the best snowy one in case nothing else exists
                continue
            chosen = cand
            break
        chosen = chosen or fallback
        if chosen:
            acq, g, pdiff, post, valid, snow = chosen
            dx, dy, peak, spread = coarse_shift(pre, post, 4, a["max_shift_m"] / res_m)
            reliable = spread * res_m <= a["max_spread_m"]
            if reliable:
                post = apply_shift(post, dx, dy)
            p = prof.copy()
            p.update(count=3, dtype="uint8", compress="deflate", predictor=2, tiled=True, blockxsize=256,
                     blockysize=256, nodata=None)
            dst = out / "images" / f"{stem}_post_disaster.tif"
            with rasterio.open(dst.with_suffix(".part"), "w", **p) as d:
                d.write(np.moveaxis(post, -1, 0))
            dst.with_suffix(".part").replace(dst)
            meta = {"stem": stem, "status": "ok", "acquisition": acq, "date": g.date.iloc[0],
                    "platform": g.platform.iloc[0], "off_nadir": float(g.off_nadir.mean()),
                    "azimuth": float(g.azimuth.mean()), "gsd": float(g.gsd.mean()),
                    "cloud_pct": float(g.cloud_pct.fillna(0).max()), "valid": valid,
                    "pre_acquisition": pre_meta.get("acquisition"), "parallax_diff": round(pdiff, 3),
                    "roof_shift_15m_building_m": round(pdiff * 15, 1),
                    "extra_white": round(snow, 3), "aligned": bool(reliable),
                    "shift_m": [round(dx * res_m, 2), round(dy * res_m, 2)] if reliable else None,
                    "align_spread_m": round(spread * res_m, 2) if np.isfinite(spread) else None,
                    "sharpness_pre": round(sharpness(pre), 3), "sharpness_post": round(sharpness(post), 3)}
        (meta_dir / f"{stem}.json").write_text(json.dumps(meta))

    run_parallel(one, todo, "post")


def step_index(cfg, out: Path) -> None:
    cities = cfg["cities"]
    rows = []
    for tif in sorted((out / "geo").glob("*_target.tif")):
        stem = tif.name.replace("_target.tif", "")
        with rasterio.open(tif) as s:
            t = s.read(1)
            b = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
            res = abs(s.transform.a)
        lon, lat = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        city = min(cities, key=lambda c: np.hypot(lon - cities[c][0], lat - cities[c][1]))
        n = lambda k: int(cv2.connectedComponents((t == k).astype(np.uint8))[0] - 1)
        meta_p = out / "post_meta" / f"{stem}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"status": "not_run"}
        rows.append({"stem": stem, "city": city, "lon": round(lon, 5), "lat": round(lat, 5), "res_m": round(res, 3),
                     "has_instances": (out / "instances" / f"{stem}.json").exists(),
                     "px_intact": int((t == 1).sum()), "px_damaged": int((t == 2).sum()), "px_destroyed": int((t == 3).sum()),
                     "n_intact": n(1), "n_damaged": n(2), "n_destroyed": n(3),
                     **{f"post_{k}": v for k, v in meta.items() if k != "stem"}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "tiles.csv", index=False)
    print(df.groupby("city").agg(tiles=("stem", "size"), with_post=("post_status", lambda s: (s == "ok").sum()),
                                 damaged=("n_damaged", "sum"), destroyed=("n_destroyed", "sum"),
                                 intact=("n_intact", "sum")).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/bright_data.yaml"))
    ap.add_argument("--steps", nargs="+", default=["labels", "pre", "catalog", "identify", "post", "index"])
    ap.add_argument("--limit", type=int, help="only the first N tiles (for testing)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    out = resolve(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out / "config_used.yaml", "w"), sort_keys=False)
    for s in a.steps:
        print(f"== {s}", flush=True)
        fn = {"labels": step_labels, "pre": step_pre, "catalog": step_catalog, "identify": step_identify,
              "post": step_post, "index": step_index}[s]
        fn(cfg, out, a.limit) if s in ("pre", "identify", "post") else fn(cfg, out)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
