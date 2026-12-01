"""ChangeOS (trained on xBD, not fine-tuned) on the BRIGHT Turkey test cities, scored like the xBD reference.

Steps:
  1. predict  raw outputs (building probability, unmasked damage) for every tile of the chosen cities (resumable)
  2. score    per building, damaged vs not, two ways:
                model footprints: the model's own building map decides what is a building (as on xBD, F1 0.86)
                given footprints: BRIGHT's expert outlines; only the damage judgement is tested
              + the same two scores on xBD hold, so the comparison is like for like
Usage: python src/run_bright_baseline.py [--config configs/changeos_bright.yaml] [--skip-predict]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bright_eval import score_run  # noqa: E402
from predict_changeos import predict  # noqa: E402
from xbd import RawPredictionStore, list_pairs  # noqa: E402


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/changeos_bright.yaml"))
    ap.add_argument("--skip-predict", action="store_true")
    ap.add_argument("--predict-only", action="store_true", help="no scoring (e.g. on Kaggle, where test labels are absent)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    base = yaml.safe_load(open(resolve(cfg["base_config"]), encoding="utf-8"))
    if cfg.get("weights"):                       # fine-tuned model: same architecture, new parameters
        base["weights"] = str(resolve(cfg["weights"]))
    data = resolve(cfg["data_dir"])
    out = resolve(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"run": cfg, "base": base}, open(out / "config_used.yaml", "w"), sort_keys=False)

    tiles = pd.read_csv(resolve(cfg["tiles"]))
    tiles = tiles[tiles.city.isin(cfg["cities"]) & (tiles.post_status == "ok")]
    stems = [s for s in tiles.stem if s in set(list_pairs(data))]
    raw = RawPredictionStore(resolve(cfg["raw_run"]))
    if not a.skip_predict:
        timing = predict(stems, data, raw, base, base["device"])
        if timing.get("pairs_predicted"):
            json.dump(timing, open(out / "timing.json", "w"), indent=2)
    if a.predict_only:
        return

    xbd = cfg.get("xbd_raw_run")
    results = score_run(raw, data, tiles.set_index("stem").loc[stems], base["loc_threshold"], cfg["bootstrap"],
                        xbd_raw=RawPredictionStore(resolve(xbd)) if xbd else None, xbd_dir=resolve(base["data_dir"]),
                        out_dir=out)
    print(results.to_string())


if __name__ == "__main__":
    main()
