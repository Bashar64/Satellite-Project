"""Step 2: score a run's predictions against the xBD targets with the official xView2 metric.

Model-agnostic: works on any PredictionStore, so the same code will score the fine-tuned model and Syria later.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from xbd import PredictionStore, disaster_of, read_targets
from xview2_metrics import DAMAGE_CLASSES, XviewScorer, bootstrap_ci

METRIC_KEYS = ("score", "localization_f1", "damage_f1") + tuple(f"damage_f1_{n}" for n in DAMAGE_CLASSES.values())
CONFUSION_ROWS = list(DAMAGE_CLASSES.values())                 # ground-truth class 1-4
CONFUSION_COLS = ["missed"] + CONFUSION_ROWS                    # predicted 0 (not a building) - 4


@dataclass
class Evaluation:
    metrics: dict              # official metric on all scored pairs
    ci95: dict                 # metric -> [low, high], bootstrap over images
    per_image: pd.DataFrame    # one row per pair
    per_disaster: pd.DataFrame # one row per disaster; per-class F1 is NaN where the class is absent
    confusion: pd.DataFrame    # pixels on GT buildings: rows = true class, cols = predicted
    scorers: list              # per-image XviewScorer (for custom regrouping)

    def save(self, run_dir: Path) -> None:
        run_dir = Path(run_dir)
        json.dump({"n_pairs": len(self.per_image), "metrics": self.metrics, "ci95_bootstrap_over_images": self.ci95},
                  open(run_dir / "metrics.json", "w"), indent=2)
        self.per_image.to_csv(run_dir / "per_image.csv", index=False)
        self.per_disaster.to_csv(run_dir / "per_disaster.csv")
        self.confusion.to_csv(run_dir / "confusion_pixels.csv")


def evaluate(store: PredictionStore, data_dir: Path, stems: list[str] | None = None, n_boot: int = 1000) -> Evaluation:
    """Score `stems` (default: every pair the store has predictions for)."""
    stems = store.done() if stems is None else [s for s in stems if store.has(s)]
    if not stems:
        raise ValueError(f"no predictions found in {store.run_dir}")
    scorers, rows = [], []
    conf = np.zeros((4, 5), np.int64)
    for s in tqdm(stems, desc="scoring", mininterval=5):
        lp, dp = store.read(s)
        lt, dt = read_targets(data_dir, s)
        sc = XviewScorer()
        sc.add(lp, dp, lt, dt)
        scorers.append(sc)
        on_bldg = (dt >= 1) & (dt <= 4)
        pred = (dp * (lp > 0))[on_bldg].astype(np.int64)
        conf += np.bincount((dt[on_bldg].astype(np.int64) - 1) * 5 + pred, minlength=20).reshape(4, 5)
        has_bldg = (lt > 0).any() or (lp > 0).any()
        rows.append({"image": s, "disaster": disaster_of(s),
                     "gt_building_px": int((lt > 0).sum()), "pred_building_px": int((lp > 0).sum()),
                     "gt_damaged_px": int(((dt >= 2) & (dt <= 4)).sum()),
                     **{f"gt_px_{n}": int((dt == c).sum()) for c, n in DAMAGE_CLASSES.items()},
                     "loc_f1": sc.loc.f1 if has_bldg else np.nan})
    per_image = pd.DataFrame(rows)

    total = XviewScorer()
    for sc in scorers:
        total.merge(sc)
    metrics = total.result()
    ci = bootstrap_ci(scorers, n_boot=n_boot, keys=METRIC_KEYS) if n_boot else {}

    groups = {}
    for sc, d in zip(scorers, per_image.disaster):
        groups.setdefault(d, XviewScorer()).merge(sc)
    dis_rows = []
    for d, sc in groups.items():
        r = sc.result()
        row = {"disaster": d, "pairs": int((per_image.disaster == d).sum()),
               "score": r["score"], "localization_f1": r["localization_f1"], "damage_f1": r["damage_f1"]}
        for c, n in DAMAGE_CLASSES.items():
            row[f"f1_{n}"] = r[f"damage_f1_{n}"] if sc.dmg[c].tp + sc.dmg[c].fn > 0 else np.nan
        dis_rows.append(row)
    per_disaster = pd.DataFrame(dis_rows).set_index("disaster").sort_values("pairs", ascending=False)
    confusion = pd.DataFrame(conf, index=CONFUSION_ROWS, columns=CONFUSION_COLS)
    return Evaluation(metrics, ci, per_image, per_disaster, confusion, scorers)
