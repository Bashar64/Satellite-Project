"""ChangeOS baseline on xBD hold, end to end: choose pairs -> predict -> evaluate -> example panels.

This file only wires the steps together; each step lives in its own module:
  xbd.py               data access + where predictions are stored
  predict_changeos.py  model inference only
  evaluate.py          official xView2 metric, per-disaster table, confusion matrix (any model)
  viz.py               colours and example panels

Usage (terminal):
  python src/run_changeos_baseline.py                 # sample size from the config (50)
  python src/run_changeos_baseline.py --sample 0      # all 933 hold pairs
Usage (notebook):   see notebooks/01_changeos_hold_results.ipynb
Re-running resumes: pairs that already have predictions are skipped.

Output folder: outputs/changeos_baseline/<split>_<full|sampleN>_seed<seed>/
  predictions/localization/<stem>.png, predictions/damage/<stem>.png, examples/*.png,
  metrics.json, per_image.csv, per_disaster.csv, confusion_pixels.csv, image_list.txt, config_used.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate  # noqa: E402
from predict_changeos import predict  # noqa: E402
from viz import save_examples  # noqa: E402
from xbd import PredictionStore, list_pairs  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/changeos_baseline.yaml"


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config(config=DEFAULT_CONFIG, data_dir=None, out_dir=None, sample=None, device=None) -> dict:
    """Read the YAML config and apply overrides. sample: None = keep config value, 0 = all pairs."""
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    if data_dir:
        cfg["data_dir"] = str(data_dir)
    if out_dir:
        cfg["out_dir"] = str(out_dir)
    if sample is not None:
        cfg["sample"] = sample or None
    if device:
        cfg["device"] = device
    return cfg


def select_pairs(cfg: dict) -> list[str]:
    """All pairs of the split, or a fixed-seed random sample of them."""
    stems = list_pairs(resolve(cfg["data_dir"]))
    if cfg.get("sample") and cfg["sample"] < len(stems):
        stems = sorted(random.Random(cfg["sample_seed"]).sample(stems, cfg["sample"]))
    return stems


def run_dir_for(cfg: dict, stems: list[str]) -> Path:
    data_dir = resolve(cfg["data_dir"])
    n_total = len(list_pairs(data_dir))
    size = "full" if len(stems) >= n_total else f"sample{len(stems)}"
    return resolve(cfg["out_dir"]) / f"{data_dir.name}_{size}_seed{cfg['sample_seed']}"


def run_baseline(config=DEFAULT_CONFIG, data_dir=None, out_dir=None, sample=None, device=None) -> Path:
    """Predict, evaluate and draw example panels; returns the run folder."""
    cfg = load_config(config, data_dir, out_dir, sample, device)
    data_dir = resolve(cfg["data_dir"])
    stems = select_pairs(cfg)
    run_dir = run_dir_for(cfg, stems)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "image_list.txt").write_text("\n".join(stems) + "\n")
    yaml.safe_dump(cfg, open(run_dir / "config_used.yaml", "w"), sort_keys=False)
    store = PredictionStore(run_dir)

    timing = predict(stems, data_dir, store, cfg, cfg["device"])
    if timing.get("pairs_predicted"):
        timing["est_full_split_hours"] = timing["s_per_pair_mean"] * len(list_pairs(data_dir)) / 3600
        json.dump(timing, open(run_dir / "timing.json", "w"), indent=2)

    ev = evaluate(store, data_dir, stems, n_boot=cfg.get("bootstrap", 1000))
    ev.save(run_dir)
    save_examples(ev.per_image, store, data_dir, run_dir / "examples", cfg["n_examples"])

    print(f"\n=== xView2 metric, {len(ev.per_image)} pairs ({run_dir.name}) ===")
    for k, v in ev.metrics.items():
        if k.startswith(("score", "localization_f1", "damage_f1")):
            lo_hi = f"   95% CI [{ev.ci95[k][0]:.4f}, {ev.ci95[k][1]:.4f}]" if k in ev.ci95 else ""
            print(f"{k:26s} {v:.4f}{lo_hi}")
    if timing.get("pairs_predicted"):
        print(f"\n{timing['s_per_pair_mean']:.1f} s/pair on {timing['device']} "
              f"-> full split ~{timing['est_full_split_hours']:.1f} h")
    print(f"outputs: {run_dir}")
    return run_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--data-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--sample", type=int, help="number of random pairs; 0 = all")
    ap.add_argument("--device")
    a = ap.parse_args()
    run_baseline(a.config, a.data_dir, a.out_dir, a.sample, a.device)


if __name__ == "__main__":
    main()
