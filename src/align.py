"""Image alignment and quality helpers shared by the Syria and BRIGHT pipelines.

Before/after satellite images of the same place are often a few metres apart. phase_shift() finds the shift
that moves `mov` onto `ref`, using phase correlation on edge images (robust to colour, light and season).
"""
from __future__ import annotations

import cv2
import numpy as np


def edges(img_rgb: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def phase_shift(ref: np.ndarray, mov: np.ndarray, max_shift_px: float, min_peak: float = 0.05):
    """(dx, dy, peak) in pixels that moves `mov` onto `ref` (same size, RGB), or None if unreliable."""
    a, b = edges(ref), edges(mov)
    (dx, dy), peak = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    if peak < min_peak or np.hypot(dx, dy) > max_shift_px:
        return None
    return dx, dy, peak


def apply_shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Move an image by (-dx, -dy) whole pixels (no interpolation blur); new edge pixels are 0."""
    dx, dy = int(round(dx)), int(round(dy))
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sharpness(img: np.ndarray) -> float:
    """Mean edge strength after normalising contrast (higher = sharper)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    return float(np.mean(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))))


def coarse_shift(ref: np.ndarray, mov: np.ndarray, factor: int = 4, max_shift_px: float = 1e9):
    """Robust whole-tile shift for large images where tall buildings lean differently in the two views.

    Phase correlation on edges of images shrunk by `factor` (roofs and small details fade, streets and blocks stay),
    then the same on each quarter of the tile. Returns (dx, dy, peak, spread_px): the shift in full-res pixels and
    the median disagreement of the quarters with it. A small spread means the shift can be trusted."""
    small = lambda x: cv2.resize(x, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    a, b = edges(small(ref)), edges(small(mov))

    def pc(x, y):
        (dx, dy), pk = cv2.phaseCorrelate(x, y, cv2.createHanningWindow(x.shape[::-1], cv2.CV_32F))
        return dx, dy, pk

    dx, dy, pk = pc(a, b)
    h, w = a.shape[0] // 2, a.shape[1] // 2
    quads = np.array([pc(a[i:i + h, j:j + w], b[i:i + h, j:j + w])[:2] for i in (0, h) for j in (0, w)])
    spread = float(np.median(np.hypot(*(quads - [dx, dy]).T))) * factor
    if np.hypot(dx, dy) * factor > max_shift_px:
        spread = float("inf")
    return dx * factor, dy * factor, pk, spread


def whiteness(img: np.ndarray) -> float:
    """Share of bright, colourless pixels (snow, cloud, haze)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return float(((hsv[..., 2] > 200) & (hsv[..., 1] < 30)).mean())


def parallax(off_nadir_deg: float, azimuth_deg: float) -> np.ndarray:
    """Horizontal displacement of a building top per metre of height, as a 2D vector (east, north).
    The difference of two of these, times a building's height, is how far its roof moves between two images."""
    t = np.tan(np.radians(off_nadir_deg))
    a = np.radians(azimuth_deg)
    return np.array([t * np.sin(a), t * np.cos(a)])
