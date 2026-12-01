"""Download the Syria 2023 earthquake data described in configs/syria_data.yaml.

Steps (each skips files that are already on disk, so re-running resumes):
  labels      UNOSAT damage points + analysis extents -> towns.gpkg (layers: aoi, damage_points)
  imagery     every Maxar Open Data ARD tile touching a town's analysis extent -> imagery/maxar/<acquisition>/
  footprints  OSM (Geofabrik) and Microsoft building footprints clipped to the towns -> footprints/*.gpkg

Every downloaded file is listed in manifest.csv (url, size, sha1) so the exact inputs can be re-checked later.

Usage:  python src/syria_download.py [--config configs/syria_data.yaml] [--steps labels imagery footprints]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import json
import math
import shutil
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import geopandas as gpd
import pandas as pd
import yaml
from shapely.geometry import box, shape

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "satellite-damage-research/0.1 (python-urllib)"}


# ---------- small helpers ----------
def get_json(url: str) -> dict:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.rows = {}
        if path.exists():
            self.rows = {r["file"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}

    def add(self, file: Path, url: str, final_url: str):
        rel = file.relative_to(self.path.parent).as_posix()
        h = hashlib.sha1()
        with open(file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.rows[rel] = {"file": rel, "url": url, "final_url": final_url, "bytes": file.stat().st_size,
                          "sha1": h.hexdigest(), "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    def save(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["file", "url", "final_url", "bytes", "sha1", "downloaded_utc"])
            w.writeheader()
            w.writerows(sorted(self.rows.values(), key=lambda r: r["file"]))


def download(url: str, dest: Path, manifest: Manifest) -> Path:
    """Stream url to dest (via a .part file). Skips if dest exists and is in the manifest."""
    rel = dest.relative_to(manifest.path.parent).as_posix()
    if dest.exists() and rel in manifest.rows and int(manifest.rows[rel]["bytes"]) == dest.stat().st_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(part, "wb") as f:
                final_url = r.geturl()
                expected = r.headers.get("Content-Length")
                shutil.copyfileobj(r, f, 1 << 20)
            if expected and part.stat().st_size != int(expected):
                raise IOError(f"truncated: {part.stat().st_size} of {expected} bytes")
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"   retry {attempt + 1} for {url}: {e}")
            time.sleep(2 ** attempt)
    part.replace(dest)
    manifest.add(dest, url, final_url)
    return dest


def quadkeys_for_bbox(minx, miny, maxx, maxy, z):
    def tile(lon, lat):
        s = math.sin(math.radians(lat))
        x = (lon + 180) / 360
        y = 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)
        return int(x * 2 ** z), int(y * 2 ** z)
    x0, y0 = tile(minx, maxy)
    x1, y1 = tile(maxx, miny)
    return {"".join(str(((tx >> i) & 1) + 2 * ((ty >> i) & 1)) for i in range(z - 1, -1, -1))
            for tx in range(x0, x1 + 1) for ty in range(y0, y1 + 1)}


# ---------- steps ----------
def step_labels(cfg, out: Path, man: Manifest) -> None:
    z = download(cfg["unosat"]["url"], out / "labels/unosat/EQ20230206SYR_SHP.zip", man)
    shp_dir = out / "labels/unosat"
    with zipfile.ZipFile(z) as zf:
        for m in zf.namelist():                      # extract without trusting member paths
            name = Path(m).name
            if name and not m.endswith("/"):
                (shp_dir / name).write_bytes(zf.read(m))
    aois, pts = [], []
    for town, layers in cfg["towns"].items():
        for layer in layers:
            ext = gpd.read_file(next(shp_dir.glob(f"*_AnalysisExtent_{layer}.shp"))).to_crs(4326)
            aois.append(gpd.GeoDataFrame({"town": [town], "unosat_layer": [layer]}, geometry=[ext.union_all()], crs=4326))
            p = gpd.read_file(next(shp_dir.glob(f"*_DamageStructure_{layer}.shp"))).to_crs(4326)
            ok = p.geometry.notna() & ~p.geometry.is_empty & p.is_valid
            ok &= p.geometry.x.between(-180, 180) & p.geometry.y.between(-90, 90)   # Al Bab has a point at -inf
            dropped = int((~ok).sum())
            p = p[ok]
            pts.append(gpd.GeoDataFrame({
                "town": town, "unosat_layer": layer,
                "damage": p["Main_Dmg"].str.strip().str.lower().str.replace("possible damaged", "possible damage"),
                "sensor": p["SensorID"], "sensor_date": p["SensorDate"].astype(str),
                "settlement": p.get("Settlement")}, geometry=p.geometry, crs=4326))
            if dropped:
                print(f"   {layer}: dropped {dropped} point(s) with invalid coordinates")
    aoi = pd.concat(aois, ignore_index=True)
    pts = pd.concat(pts, ignore_index=True)
    aoi.to_file(out / "towns.gpkg", layer="aoi", driver="GPKG")
    pts.to_file(out / "towns.gpkg", layer="damage_points", driver="GPKG")
    print(pts.groupby(["town", "damage"]).size().unstack(fill_value=0).to_string())


def step_imagery(cfg, out: Path, man: Manifest) -> None:
    aoi = gpd.read_file(out / "towns.gpkg", layer="aoi").dissolve("town").geometry
    aoi_all = aoi.union_all()
    col_url = cfg["maxar"]["collection"]
    acq_urls = [urljoin(col_url, l["href"]) for l in get_json(col_url)["links"] if l["rel"] == "child"]
    event = cfg["event_date"]

    def tiles_of(acq_url):
        c = get_json(acq_url)
        bbs = c["extent"]["spatial"]["bbox"]
        if not any(aoi_all.intersects(box(*b)) for b in (bbs[1:] or bbs)):
            return []
        rows = []
        for l in c["links"]:
            if l["rel"] != "item":
                continue
            item_url = urljoin(acq_url, l["href"])
            it = get_json(item_url)
            g = shape(it["geometry"])
            cover = {t: a.intersection(g).area / a.area for t, a in aoi.items() if a.intersects(g)}
            if not cover:
                continue
            p = it["properties"]
            for t, frac in cover.items():
                rows.append({"town": t, "phase": "pre" if p["datetime"][:10] < event else "post",
                             "date": p["datetime"][:10], "acquisition": c["id"], "quadkey": p.get("quadkey"),
                             "platform": p.get("platform"), "gsd_m": p.get("gsd"), "off_nadir_deg": p.get("view:off_nadir"),
                             "sun_elevation_deg": p.get("view:sun_elevation"), "cloud_pct": p.get("tile:clouds_percent"),
                             "aoi_fraction": round(frac, 4), "item_url": item_url,
                             **{f"{a}_url": urljoin(item_url, it["assets"][a]["href"]) for a in cfg["maxar"]["assets"]}})
        return rows

    with cf.ThreadPoolExecutor(16) as ex:
        tiles = pd.DataFrame([r for rs in ex.map(tiles_of, acq_urls) for r in rs])
    tiles = tiles.sort_values(["town", "phase", "date", "quadkey"]).reset_index(drop=True)
    (out / "imagery").mkdir(parents=True, exist_ok=True)
    tiles.to_csv(out / "imagery/maxar_tiles.csv", index=False)

    jobs = {}
    for _, r in tiles.iterrows():
        for a in cfg["maxar"]["assets"]:
            url = r[f"{a}_url"]
            jobs[url] = out / "imagery/maxar" / r.acquisition / Path(url).name.replace(r.acquisition, r.quadkey)
    print(f"   {len(tiles.drop_duplicates(['acquisition', 'quadkey']))} tiles, {len(jobs)} files to fetch")
    done = 0
    with cf.ThreadPoolExecutor(4) as ex:
        for f in cf.as_completed([ex.submit(download, u, d, man) for u, d in jobs.items()]):
            f.result()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                man.save()
                print(f"   {done}/{len(jobs)} files")
    summary = tiles.groupby(["town", "phase", "date", "acquisition", "platform"]).agg(
        tiles=("quadkey", "nunique"), aoi_covered=("aoi_fraction", "sum"), off_nadir=("off_nadir_deg", "mean"))
    print(summary.round(2).to_string())


def step_footprints(cfg, out: Path, man: Manifest) -> None:
    fp = cfg["footprints"]
    aoi = gpd.read_file(out / "towns.gpkg", layer="aoi").dissolve("town").reset_index()[["town", "geometry"]]
    bounds = tuple(aoi.total_bounds)

    # OSM: whole-country zip from Geofabrik, keep only buildings inside the towns
    z = download(fp["osm_url"], out / "footprints/osm/syria-latest-free.shp.zip", man)
    osm = gpd.read_file(f"zip://{z.as_posix()}!{fp['osm_layer']}.shp", bbox=bounds)
    osm = gpd.sjoin(osm, aoi, predicate="intersects", how="inner").drop(columns="index_right")
    osm[["osm_id", "type", "name", "town", "geometry"]].to_file(out / "footprints/buildings_osm.gpkg", driver="GPKG")

    # Microsoft Global ML Building Footprints: quadkey files that cover the towns
    links = pd.read_csv(fp["microsoft_links"], dtype=str)
    links = links[links.Location == fp["microsoft_region"]]
    want = set()
    for g in aoi.geometry:
        want |= quadkeys_for_bbox(*g.bounds, fp["microsoft_zoom"])
    links = links[links.QuadKey.isin(want)]
    feats = []
    for _, r in links.iterrows():
        f = download(r.Url, out / f"footprints/microsoft/{r.QuadKey}.csv.gz", man)
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                feats.append({"geometry": shape(d["geometry"]), "confidence": d["properties"].get("confidence"),
                              "height": d["properties"].get("height"), "quadkey": r.QuadKey})
    ms = gpd.GeoDataFrame(feats, crs=4326)
    ms = gpd.sjoin(ms, aoi, predicate="intersects", how="inner").drop(columns="index_right")
    ms.to_file(out / "footprints/buildings_microsoft.gpkg", driver="GPKG")
    print(pd.DataFrame({"osm": osm.groupby("town").size(), "microsoft": ms.groupby("town").size()}).fillna(0).astype(int).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/syria_data.yaml"))
    ap.add_argument("--steps", nargs="+", default=["labels", "imagery", "footprints"])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    out = Path(cfg["out_dir"])
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config_used.yaml")
    man = Manifest(out / "manifest.csv")
    for s in a.steps:
        print(f"== {s}")
        {"labels": step_labels, "imagery": step_imagery, "footprints": step_footprints}[s](cfg, out, man)
        man.save()
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
