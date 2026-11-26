"""xBD data access and the on-disk layout for predictions (shared by every model and every step).

Dataset layout (as extracted from the xView2 tarballs):
    <split>/images/<stem>_pre_disaster.png, <stem>_post_disaster.png
    <split>/targets/<stem>_pre_disaster_target.png   (0 = background, 1 = building)
    <split>/targets/<stem>_post_disaster_target.png  (0 = background, 1-4 = damage class)
where <stem> is "<disaster>_<8-digit id>", e.g. "socal-fire_00001400".

Prediction layout of a run folder (one file per pair in each folder, same values as the targets):
    <run>/predictions/localization/<stem>.png   (0/1)
    <run>/predictions/damage/<stem>.png         (0-4)
"""
from __future__ import annotations

from pathlib import Path

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # GeoTIFF geo tags trigger harmless warnings
import cv2  # noqa: E402
import numpy as np


IMAGE_EXTS = (".png", ".tif")      # xBD ships PNG; prepared BRIGHT tiles are GeoTIFF


def list_pairs(data_dir: Path) -> list[str]:
    """Stems that have both a pre and a post image."""
    d = Path(data_dir) / "images"
    stems = sorted({p.name.rsplit("_pre_disaster", 1)[0] for p in d.glob("*_pre_disaster.*") if p.suffix in IMAGE_EXTS})
    stems = [s for s in stems if _image_path(d, s, "post") is not None]
    if not stems:
        raise FileNotFoundError(f"No *_pre_disaster.png/.tif pairs in {d}")
    return stems


def _image_path(d: Path, stem: str, phase: str):
    for ext in IMAGE_EXTS:
        p = d / f"{stem}_{phase}_disaster{ext}"
        if p.exists():
            return p
    return None


def disaster_of(stem: str) -> str:
    return stem.rsplit("_", 1)[0]


def read_rgb(path: Path) -> np.ndarray:
    # xBD PNGs are RGB with a tRNS chunk; IMREAD_COLOR drops the fake alpha (same pixels as skimage.imread)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_pair(data_dir: Path, stem: str) -> tuple[np.ndarray, np.ndarray]:
    """(pre, post) RGB uint8 images."""
    d = Path(data_dir) / "images"
    paths = [_image_path(d, stem, ph) for ph in ("pre", "post")]
    if None in paths:
        raise FileNotFoundError(f"pre/post image for {stem} in {d}")
    return read_rgb(paths[0]), read_rgb(paths[1])


def read_targets(data_dir: Path, stem: str) -> tuple[np.ndarray, np.ndarray]:
    """(localization target, damage target) uint8 masks."""
    t = Path(data_dir) / "targets"
    loc = cv2.imread(str(t / f"{stem}_pre_disaster_target.png"), cv2.IMREAD_UNCHANGED)
    dmg = cv2.imread(str(t / f"{stem}_post_disaster_target.png"), cv2.IMREAD_UNCHANGED)
    if loc is None or dmg is None:
        raise FileNotFoundError(f"targets for {stem} in {t}")
    return loc, dmg


class PredictionStore:
    """Reads and writes a run's predictions: predictions/localization/<stem>.png + predictions/damage/<stem>.png."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.loc_dir = self.run_dir / "predictions" / "localization"
        self.dmg_dir = self.run_dir / "predictions" / "damage"

    def write(self, stem: str, loc: np.ndarray, dmg: np.ndarray) -> None:
        self.loc_dir.mkdir(parents=True, exist_ok=True)
        self.dmg_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.loc_dir / f"{stem}.png"), loc.astype(np.uint8))
        cv2.imwrite(str(self.dmg_dir / f"{stem}.png"), dmg.astype(np.uint8))  # written last = "pair is done"

    def read(self, stem: str) -> tuple[np.ndarray, np.ndarray]:
        loc = cv2.imread(str(self.loc_dir / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        dmg = cv2.imread(str(self.dmg_dir / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if loc is None or dmg is None:
            raise FileNotFoundError(f"predictions for {stem} in {self.run_dir}")
        return loc, dmg

    def has(self, stem: str) -> bool:
        return (self.dmg_dir / f"{stem}.png").exists() and (self.loc_dir / f"{stem}.png").exists()

    def done(self) -> list[str]:
        """Stems with both prediction files."""
        if not self.dmg_dir.exists():
            return []
        return sorted(p.stem for p in self.dmg_dir.glob("*.png") if (self.loc_dir / p.name).exists())


class RawPredictionStore(PredictionStore):
    """The model's outputs before any threshold, so thresholds can be changed without re-running the model:
        predictions/localization_prob/<stem>.png   building probability x 255 (uint8)
        predictions/damage_unmasked/<stem>.png     damage argmax 0-4 everywhere, not cut to the building mask
    `damage_unmasked` is also what footprint-based scoring needs (outlines from OSM/Microsoft instead of the model)."""

    def __init__(self, run_dir: Path):
        super().__init__(run_dir)
        self.loc_dir = self.run_dir / "predictions" / "localization_prob"
        self.dmg_dir = self.run_dir / "predictions" / "damage_unmasked"


def apply_threshold(raw: RawPredictionStore, dst: PredictionStore, stems: list[str], threshold: float) -> None:
    """Turn raw outputs into building/damage masks at `threshold` (same rule as the model: damage x building)."""
    for s in stems:
        prob, dmg_raw = raw.read(s)
        loc = (prob > threshold * 255 - 0.5).astype(np.uint8)   # prob was rounded to 1/255: same as p >= threshold
        dst.write(s, loc, dmg_raw * loc)
