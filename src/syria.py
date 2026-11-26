"""Syria data access: which Maxar tiles cover a town, and before/after image crops around a building.

Tiles live in data/syria_data/imagery/maxar/<acquisition>/<quadkey>-visual.tif (3-band RGB, UTM 37N, 0.31 m pixels)
with a matching <quadkey>-data-mask.gpkg outlining the valid pixels. maxar_tiles.csv lists them per town.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from shapely.geometry import box

CRS = "EPSG:32637"   # UTM 37N, the CRS of every Maxar tile used here


class TownImagery:
    """The pre- and post-event tiles chosen for one town."""

    def __init__(self, data_dir: Path, town: str, pre: list[str], post: list[str]):
        self.data_dir = Path(data_dir)
        tiles = pd.read_csv(self.data_dir / "imagery/maxar_tiles.csv", dtype={"quadkey": str})
        tiles = tiles[tiles.town == town].drop_duplicates(["acquisition", "quadkey"])
        self.tiles = {phase: tiles[tiles.acquisition.isin(acqs)] for phase, acqs in (("pre", pre), ("post", post))}
        for phase, t in self.tiles.items():
            if t.empty:
                raise ValueError(f"{town}: no {phase} tiles for acquisitions {pre if phase == 'pre' else post}")
        self.masks = {phase: self._mask(t) for phase, t in self.tiles.items()}
        self.preference = {a: i for acqs in (pre, post) for i, a in enumerate(acqs)}   # config order = preferred

    def _path(self, r, kind: str) -> Path:
        return self.data_dir / "imagery/maxar" / r.acquisition / f"{r.quadkey}-{kind}"

    def _mask(self, t: pd.DataFrame) -> gpd.GeoDataFrame:
        parts = [gpd.read_file(self._path(r, "data-mask.gpkg")).to_crs(CRS).union_all() for r in t.itertuples()]
        return gpd.GeoDataFrame({"acquisition": t.acquisition.values, "date": t.date.values,
                                 "path": [self._path(r, "visual.tif") for r in t.itertuples()]}, geometry=parts, crs=CRS)

    def covered(self, geom_utm) -> pd.Series:
        """For each geometry (GeoSeries in UTM): is it fully inside both a pre and a post image?"""
        return geom_utm.within(self.masks["pre"].union_all()) & geom_utm.within(self.masks["post"].union_all())

    def crop(self, phase: str, cx: float, cy: float, half_m: float, res: float = 0.3) -> np.ndarray:
        """RGB uint8 crop of (2*half_m) metres around a UTM point, from the first acquisition in the config list
        that covers the point (list them sharpest first)."""
        return self.crop_dated(phase, cx, cy, half_m, res)[0]

    def crop_dated(self, phase: str, cx: float, cy: float, half_m: float, res: float = 0.3) -> tuple[np.ndarray, str]:
        """Like crop(), also returns the acquisition date."""
        m = self.masks[phase]
        m = m[m.contains(box(cx - half_m, cy - half_m, cx + half_m, cy + half_m).centroid)]
        if m.empty:
            raise ValueError(f"no {phase} image at {cx:.0f}, {cy:.0f}")
        m = m.assign(rank=m.acquisition.map(self.preference)).sort_values(["rank", "date"])
        first = m.acquisition.iloc[0]
        srcs = [_open(str(p)) for p in m[m.acquisition == first].path]
        img, _ = merge(srcs, bounds=(cx - half_m, cy - half_m, cx + half_m, cy + half_m), res=res, nodata=0)
        return np.moveaxis(img[:3], 0, -1), m.date.iloc[0]

    def _shift(self, pre: np.ndarray, post: np.ndarray, reg_half_m: float, max_shift_m: float, res: float):
        """(dx, dy) in pixels that moves `post` onto `pre`, or None. Phase correlation on edge images
        (gradient magnitude), which copes better with season, light and colour differences than raw brightness."""
        def edges(img):
            g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
            return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        c, r = pre.shape[0] // 2, int(round(reg_half_m / res))
        a, b = edges(pre)[c - r:c + r, c - r:c + r], edges(post)[c - r:c + r, c - r:c + r]
        (dx, dy), peak = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
        return (dx, dy) if peak > 0.05 and np.hypot(dx, dy) * res <= max_shift_m else None

    def town_shift(self, reg_half_m: float = 40, max_shift_m: float = 12, res: float = 0.3, n: int = 30):
        """Typical shift between the pre and post images of this town (median over n random spots).
        Used when a single building can't be aligned on its own."""
        if getattr(self, "_town_shift", None) is None:
            area = self.masks["pre"].union_all().intersection(self.masks["post"].union_all()).buffer(-80)
            rng = np.random.default_rng(0)
            x0, y0, x1, y1 = area.bounds
            shifts = []
            for _ in range(n * 20):
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
                if not area.contains(box(x, y, x, y).centroid):
                    continue
                pad = reg_half_m + max_shift_m
                s = self._shift(self.crop("pre", x, y, pad, res), self.crop("post", x, y, pad, res), reg_half_m, max_shift_m, res)
                if s:
                    shifts.append(s)
                if len(shifts) >= n:
                    break
            self._town_shift = tuple(np.median(shifts, axis=0)) if shifts else (0.0, 0.0)
        return self._town_shift

    def aligned_pair(self, cx: float, cy: float, half_m: float, reg_half_m: float = 40, max_shift_m: float = 12,
                     res: float = 0.3, match_sharpness: bool = True) -> dict:
        """Before/after crops around a point, with the after image shifted onto the before image and its colours
        matched to it, so the remaining differences are real changes (plus building lean and shadows).
        If this spot can't be aligned on its own, the town's typical shift is used instead."""
        from skimage.exposure import match_histograms

        pad = max(half_m, reg_half_m) + max_shift_m
        pre, d_pre = self.crop_dated("pre", cx, cy, pad, res)
        post, d_post = self.crop_dated("post", cx, cy, pad, res)
        n = pre.shape[0]
        c = n // 2
        shift = self._shift(pre, post, reg_half_m, max_shift_m, res)
        how = "local"
        if shift is None:
            shift, how = self.town_shift(reg_half_m, max_shift_m, res), "town"
        dx, dy = round(shift[0]), round(shift[1])      # whole pixels (0.3 m): no interpolation blur
        post = cv2.warpAffine(post, np.float32([[1, 0, -dx], [0, 1, -dy]]), (n, n), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT)
        k = int(round(half_m / res))
        pre, post = pre[c - k:c + k, c - k:c + k], post[c - k:c + k, c - k:c + k]
        post = match_histograms(post, pre, channel_axis=-1).astype(np.uint8)
        if match_sharpness:
            post = _match_sharpness(post, pre)
        # same contrast stretch for both, from the before image
        lo, hi = np.percentile(pre.reshape(-1, 3), [1, 99], axis=0)
        stretch = lambda a: np.clip((a.astype(np.float32) - lo) / np.maximum(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        return {"pre": stretch(pre), "post": stretch(post), "pre_date": d_pre, "post_date": d_post,
                "shift_m": (round(dx * res, 1), round(dy * res, 1)), "aligned_by": how}


def sharpness(img: np.ndarray) -> float:
    """Mean edge strength of a crop after normalising its contrast (higher = sharper)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    return float(np.mean(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))))


def _match_sharpness(img: np.ndarray, ref: np.ndarray, sigma: float = 1.5, max_amount: float = 2.0) -> np.ndarray:
    """Unsharp-mask `img` just enough that its edge strength matches `ref` (display only; never sharpens past it)."""
    target = sharpness(ref)
    if sharpness(img) >= target:
        return img
    f = img.astype(np.float32)
    detail = f - cv2.GaussianBlur(f, (0, 0), sigma)
    best = img
    for amount in np.arange(0.25, max_amount + 1e-6, 0.25):
        out = np.clip(f + amount * detail, 0, 255).astype(np.uint8)
        best = out
        if sharpness(out) >= target:
            break
    return best


@lru_cache(maxsize=64)
def _open(path: str):
    return rasterio.open(path)
