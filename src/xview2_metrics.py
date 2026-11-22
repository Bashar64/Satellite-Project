"""Official xView2 scoring, re-implemented from DIUx-xView/xView2_scoring (xview2_metrics.py).

- Localization F1: pixel-wise binary F1 (building vs background), TP/FP/FN summed over all images.
- Damage F1: computed only on pixels that are buildings in the ground truth; the predicted damage is
  first masked by the predicted localization. Per-class F1 for classes 1..4 (no/minor/major/destroyed),
  TP/FP/FN summed over all images, combined with a harmonic mean.
- Score = 0.3 * localization F1 + 0.7 * damage F1.

Can also be run standalone on a folder of submission PNGs:
    python src/xview2_metrics.py --pred-dir <submission> --targ-dir data/xbd/test/targets
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DAMAGE_CLASSES = {1: "no-damage", 2: "minor-damage", 3: "major-damage", 4: "destroyed"}
IGNORE_INDEX = 255


@dataclass
class F1Counter:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, tp, fn, fp):
        self.tp += int(tp)
        self.fn += int(fn)
        self.fp += int(fp)

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self):
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 0.0


def _tp_fn_fp(pred, targ, c):
    tp = np.logical_and(pred == c, targ == c).sum()
    fn = np.logical_and(pred != c, targ == c).sum()
    fp = np.logical_and(pred == c, targ != c).sum()
    return tp, fn, fp


def harmonic_mean(xs):
    # same epsilon as the official scorer
    return len(xs) / sum((x + 1e-6) ** -1 for x in xs)


@dataclass
class XviewScorer:
    loc: F1Counter = field(default_factory=F1Counter)
    dmg: dict = field(default_factory=lambda: {c: F1Counter() for c in DAMAGE_CLASSES})

    def add(self, loc_pred, dmg_pred, loc_targ, dmg_targ):
        """All inputs are HxW integer arrays. loc_* > 0 means building; dmg_* in 0..4.
        Damage-target pixels equal to 255 (unlabelled) are ignored, as in the official scorer."""
        lp_b = (loc_pred > 0).astype(np.uint8)
        lt_b = (loc_targ > 0).astype(np.uint8)
        dt_b = (dmg_targ > 0) & (dmg_targ != IGNORE_INDEX)
        self.loc.add(*_tp_fn_fp(lp_b, lt_b, 1))
        dp = (dmg_pred * lp_b)[dt_b]
        dt = dmg_targ[dt_b]
        for c in DAMAGE_CLASSES:
            self.dmg[c].add(*_tp_fn_fp(dp, dt, c))

    def merge(self, other: "XviewScorer"):
        self.loc.add(other.loc.tp, other.loc.fn, other.loc.fp)
        for c in DAMAGE_CLASSES:
            o = other.dmg[c]
            self.dmg[c].add(o.tp, o.fn, o.fp)

    def result(self) -> dict:
        lf1 = self.loc.f1
        df1s = [self.dmg[c].f1 for c in DAMAGE_CLASSES]
        df1 = harmonic_mean(df1s)
        return {
            "score": 0.3 * lf1 + 0.7 * df1,
            "localization_f1": lf1,
            "localization_precision": self.loc.precision,
            "localization_recall": self.loc.recall,
            "damage_f1": df1,
            **{f"damage_f1_{name}": self.dmg[c].f1 for c, name in DAMAGE_CLASSES.items()},
            **{f"damage_precision_{name}": self.dmg[c].precision for c, name in DAMAGE_CLASSES.items()},
            **{f"damage_recall_{name}": self.dmg[c].recall for c, name in DAMAGE_CLASSES.items()},
        }


def bootstrap_ci(per_image: list["XviewScorer"], n_boot=2000, seed=0, alpha=0.05,
                 keys=("score", "localization_f1", "damage_f1")) -> dict:
    """Percentile bootstrap over images: resample images with replacement, re-pool TP/FP/FN, re-score.
    Shows how much a score from a small sample could move with a different draw of images."""
    rng = np.random.default_rng(seed)
    counts = np.array([[s.loc.tp, s.loc.fn, s.loc.fp] + [v for c in DAMAGE_CLASSES
                       for v in (s.dmg[c].tp, s.dmg[c].fn, s.dmg[c].fp)] for s in per_image], dtype=np.int64)
    out = {k: [] for k in keys}
    for _ in range(n_boot):
        tot = counts[rng.integers(0, len(counts), len(counts))].sum(0)
        sc = XviewScorer()
        sc.loc.add(*tot[0:3])
        for i, c in enumerate(DAMAGE_CLASSES):
            sc.dmg[c].add(*tot[3 + 3 * i: 6 + 3 * i])
        r = sc.result()
        for k in keys:
            out[k].append(r[k])
    return {k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))] for k, v in out.items()}


def _read(p):
    import cv2
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(p)
    return a


def score_folder(pred_dir: Path, targ_dir: Path) -> dict:
    """Score xView2-style submission PNGs (<stem>_localization_..._prediction.png) against
    xBD targets (<disaster>_<id>_pre_disaster_target.png / _post_disaster_target.png)."""
    scorer = XviewScorer()
    preds = sorted(pred_dir.glob("*_localization_disaster_prediction.png"))
    for lp in preds:
        stem = lp.name.replace("_localization_disaster_prediction.png", "")
        dp = lp.with_name(f"{stem}_damage_disaster_prediction.png")
        scorer.add(_read(lp), _read(dp),
                   _read(targ_dir / f"{stem}_pre_disaster_target.png"),
                   _read(targ_dir / f"{stem}_post_disaster_target.png"))
    res = scorer.result()
    res["n_images"] = len(preds)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--targ-dir", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(score_folder(a.pred_dir, a.targ_dir), indent=2))
