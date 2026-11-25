"""Choose the building threshold on a small dev set, then measure the gain on the remaining hold pairs.

Why: 92% of ChangeOS localization errors on xBD hold are outlines drawn too wide, not missed buildings,
so a stricter threshold should help. The threshold is chosen on `dev_pairs` random pairs only and reported
on the other pairs, so the reported gain is not tuned on the data it is measured on.

Steps (resumable):
  1. save raw outputs (building probability, unmasked damage) for every hold pair  -> raw_run/
  2. on the dev pairs, score each threshold (pixel localization F1)                 -> out_dir/dev_thresholds.csv
  3. on the other pairs, official xView2 metric + building-level F1 at 0.5 vs best  -> out_dir/test_comparison.csv
Usage: python src/tune_threshold.py [--config configs/threshold_study.yaml]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from building_eval import binary_scores, bootstrap_binary_f1, xbd_building_table  # noqa: E402
from evaluate import evaluate  # noqa: E402
from predict_changeos import predict  # noqa: E402
from xbd import PredictionStore, RawPredictionStore, apply_threshold, list_pairs, read_targets  # noqa: E402


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def loc_f1_at(raw: RawPredictionStore, data_dir: Path, stems: list[str], thresholds: list[float]) -> pd.Series:
    """Pooled pixel localization F1 for each threshold."""
    acc = np.zeros((len(thresholds), 3))
    for s in stems:
        prob, _ = raw.read(s)
        lt = read_targets(data_dir, s)[0] > 0
        for i, t in enumerate(thresholds):
            p = prob > t * 255 - 0.5
            acc[i] += [(p & lt).sum(), (p & ~lt).sum(), (~p & lt).sum()]
    return pd.Series(2 * acc[:, 0] / (2 * acc[:, 0] + acc[:, 1] + acc[:, 2]), index=thresholds, name="loc_f1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/threshold_study.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config, encoding="utf-8"))
    base = yaml.safe_load(open(resolve(cfg["base_config"]), encoding="utf-8"))
    data_dir = resolve(base["data_dir"])
    out = resolve(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"study": cfg, "base": base}, open(out / "config_used.yaml", "w"), sort_keys=False)

    stems = list_pairs(data_dir)
    raw = RawPredictionStore(resolve(cfg["raw_run"]))
    predict(stems, data_dir, raw, base, base["device"])

    dev = sorted(random.Random(cfg["dev_seed"]).sample(stems, cfg["dev_pairs"]))
    test = [s for s in stems if s not in set(dev)]
    (out / "dev_pairs.txt").write_text("\n".join(dev) + "\n")
    curve = loc_f1_at(raw, data_dir, dev, cfg["thresholds"])
    curve.rename_axis("threshold").to_csv(out / "dev_thresholds.csv")
    best = float(curve.idxmax())
    print(curve.round(4).to_string(), f"\nbest on dev: {best}")

    rows, results = {}, {}
    for t in sorted({0.5, best}):
        store = PredictionStore(out / f"t{t:.2f}")
        apply_threshold(raw, store, test, t)
        ev = evaluate(store, data_dir, test, n_boot=cfg["bootstrap"])
        ev.save(store.run_dir)
        b = xbd_building_table(store, data_dir, test)
        b.to_csv(store.run_dir / "buildings.csv", index=False)
        bs = binary_scores(b)
        lo, hi = bootstrap_binary_f1(b, n_boot=cfg["bootstrap"])
        rows[f"threshold {t:.2f}"] = {**{k: ev.metrics[k] for k in ("score", "localization_f1", "damage_f1")},
                                      "loc_f1_ci95": ev.ci95["localization_f1"],
                                      "building_f1_damaged": bs.f1, "building_f1_ci95": [lo, hi],
                                      "buildings_detected": bs.detected}
        results[t] = ev
    table = pd.DataFrame(rows)
    table.to_csv(out / "test_comparison.csv")
    json.dump({"best_threshold": best, "dev_pairs": len(dev), "test_pairs": len(test)},
              open(out / "summary.json", "w"), indent=2)
    print(f"\n=== {len(test)} test pairs (dev pairs excluded) ===")
    print(table.to_string())


if __name__ == "__main__":
    main()
