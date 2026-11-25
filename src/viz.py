"""Shared colors and image-panel drawing for damage maps (used by run scripts and notebooks).

Damage palette validated with the dataviz validator (light surface): passes lightness, chroma,
colour-blind separation and normal-vision checks. Green and amber are below 3:1 contrast on white,
so every chart that uses them also labels the classes in text.
"""
from __future__ import annotations

import numpy as np

DAMAGE_NAMES = {1: "no damage", 2: "minor", 3: "major", 4: "destroyed"}
DAMAGE_HEX = {1: "#1baf7a", 2: "#eda100", 3: "#d95926", 4: "#a1201a"}
DAMAGE_RGB = {c: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for c, h in DAMAGE_HEX.items()}

# chart chrome (reference palette, light mode)
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # categorical slots 1-3
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def overlay(img_rgb: np.ndarray, dmg: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """Blend damage classes 1-4 onto an RGB image; other values (0, 255) are left untouched."""
    out = img_rgb.astype(np.float32).copy()
    for c, rgb in DAMAGE_RGB.items():
        m = dmg == c
        out[m] = (1 - alpha) * out[m] + alpha * np.array(rgb, np.float32)
    return out.astype(np.uint8)


def save_panel_cv2(path, pre_rgb, post_rgb, dmg_pred, dmg_targ, title, size=512):
    """Write a 4-tile PNG: before | after | prediction | ground truth, with a class legend."""
    import cv2

    tiles = [pre_rgb, post_rgb, overlay(post_rgb, dmg_pred), overlay(post_rgb, dmg_targ)]
    tiles = [cv2.cvtColor(cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR) for t in tiles]
    for t, name in zip(tiles, ["before (pre)", "after (post)", "prediction", "ground truth"]):
        cv2.rectangle(t, (0, 0), (size, 30), (0, 0, 0), -1)
        cv2.putText(t, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    legend = np.full((40, 4 * size, 3), 252, np.uint8)
    cv2.putText(legend, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (11, 11, 11), 2, cv2.LINE_AA)
    x = 4 * size - 760
    for c, name in DAMAGE_NAMES.items():
        r, g, b = DAMAGE_RGB[c]
        cv2.rectangle(legend, (x, 12), (x + 20, 32), (b, g, r), -1)
        cv2.putText(legend, name, (x + 28, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (11, 11, 11), 1, cv2.LINE_AA)
        x += 190
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles), legend]))


def save_examples(per_image, store, data_dir, out_dir, n=5):
    """Panels for the n pairs with the most damaged-building pixels in the ground truth.
    per_image: Evaluation.per_image; store: xbd.PredictionStore."""
    from pathlib import Path
    from xbd import read_pair, read_targets

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = per_image.sort_values(["gt_damaged_px", "gt_building_px"], ascending=False).head(n)
    for _, r in picks.iterrows():
        pre, post = read_pair(data_dir, r.image)
        _, dmg_pred = store.read(r.image)
        _, dmg_targ = read_targets(data_dir, r.image)
        save_panel_cv2(out_dir / f"{r.image}.png", pre, post, dmg_pred, np.where(dmg_targ <= 4, dmg_targ, 0),
                       f"{r.image}   localization F1 {r.loc_f1:.3f}")
    return list(picks.image)
