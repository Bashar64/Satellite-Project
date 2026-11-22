"""ChangeOS (Swin-T, trained on xView2 train+tier3) on the xBD hold split, scored with the xView2 metric.

Steps per image pair:
  1. read pre/post PNG as RGB, normalise with ImageNet mean/std, stack to a (1, 6, 1024, 1024) tensor
  2. model -> building probability (1 channel, sigmoid) + damage probabilities (5 channels, softmax)
  3. localization = prob > 0.5; damage = argmax(5 channels) * localization
  4. save as xView2 submission PNGs and accumulate the official metric against data/xbd/hold/targets

Usage:
  python src/run_changeos_baseline.py --config configs/changeos_baseline.yaml            # 50-pair sample
  python src/run_changeos_baseline.py --config configs/changeos_baseline.yaml --sample 0 # all 933 pairs
Re-running the same command resumes: pairs that already have prediction PNGs are only re-scored.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import random
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xview2_metrics import DAMAGE_CLASSES, XviewScorer, bootstrap_ci  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

DMG_COLORS_BGR = {1: (80, 200, 60), 2: (0, 220, 255), 3: (0, 130, 255), 4: (40, 40, 230)}


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ----------------------------------------------------------------------------- data
def list_pairs(data_dir: Path):
    stems = sorted(p.name.replace("_pre_disaster.png", "") for p in (data_dir / "images").glob("*_pre_disaster.png"))
    if not stems:
        raise SystemExit(f"No *_pre_disaster.png in {data_dir / 'images'}")
    return stems


def read_rgb(path: Path):
    # The xBD PNGs are RGB with a tRNS chunk; IMREAD_COLOR drops the fake alpha -> same pixels as skimage.imread
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_input(pre_rgb, post_rgb, mean, std):
    x = np.concatenate([pre_rgb, post_rgb], axis=2).astype(np.float32) / 255.0
    x = (x - np.tile(mean, 2)) / np.tile(std, 2)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


def read_targets(data_dir: Path, stem: str):
    t = data_dir / "targets"
    lt = cv2.imread(str(t / f"{stem}_pre_disaster_target.png"), cv2.IMREAD_UNCHANGED)
    dt = cv2.imread(str(t / f"{stem}_post_disaster_target.png"), cv2.IMREAD_UNCHANGED)
    if lt is None or dt is None:
        raise FileNotFoundError(f"targets for {stem}")
    return lt, dt


# ----------------------------------------------------------------------------- model
def load_model(cfg, device):
    from torchange.models.changeos import ChangeOS
    model = ChangeOS.from_pretrained(cfg["model_id"], revision=cfg.get("model_revision"))
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, x, device, thr):
    out = model(x.to(device))
    loc = (out["t1_semantic_prediction"][0, 0] > thr)
    dam = out["change_prediction"][0].argmax(0) * loc
    return loc.to(torch.uint8).cpu().numpy(), dam.to(torch.uint8).cpu().numpy()


# ----------------------------------------------------------------------------- visualization
def overlay(img_bgr, dmg):
    out = img_bgr.copy()
    for c, col in DMG_COLORS_BGR.items():
        m = dmg == c
        out[m] = (0.35 * img_bgr[m] + 0.65 * np.array(col)).astype(np.uint8)
    return out


def save_panel(path, pre_rgb, post_rgb, dmg_pred, dmg_targ, title, size=512):
    pre, post = cv2.cvtColor(pre_rgb, cv2.COLOR_RGB2BGR), cv2.cvtColor(post_rgb, cv2.COLOR_RGB2BGR)
    tiles = [pre, post, overlay(post, dmg_pred), overlay(post, np.where(dmg_targ <= 4, dmg_targ, 0))]
    tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in tiles]
    for t, name in zip(tiles, ["before (pre)", "after (post)", "prediction", "ground truth"]):
        cv2.rectangle(t, (0, 0), (size, 30), (0, 0, 0), -1)
        cv2.putText(t, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    legend = np.full((40, 4 * size, 3), 255, np.uint8)
    cv2.putText(legend, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    x = 4 * size - 760
    for c, name in [(1, "no damage"), (2, "minor"), (3, "major"), (4, "destroyed")]:
        cv2.rectangle(legend, (x, 12), (x + 20, 32), DMG_COLORS_BGR[c], -1)
        cv2.putText(legend, name, (x + 28, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        x += 190
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles), legend]))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/changeos_baseline.yaml"))
    ap.add_argument("--data-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--sample", type=int, help="number of random pairs; 0 = all")
    ap.add_argument("--device")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.sample is not None:
        cfg["sample"] = args.sample or None
    if args.device:
        cfg["device"] = args.device

    data_dir = resolve(cfg["data_dir"])
    device = torch.device("cuda" if cfg["device"] == "auto" and torch.cuda.is_available()
                          else ("cpu" if cfg["device"] == "auto" else cfg["device"]))
    mean, std = np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)

    stems = list_pairs(data_dir)
    n_total = len(stems)
    if cfg.get("sample"):
        stems = sorted(random.Random(cfg["sample_seed"]).sample(stems, min(cfg["sample"], n_total)))
    run = f"{data_dir.name}_{'sample' + str(len(stems)) if len(stems) < n_total else 'full'}_seed{cfg['sample_seed']}"
    out = resolve(cfg["out_dir"]) / run
    sub_dir, ex_dir = out / "submission", out / "examples"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ex_dir.mkdir(parents=True, exist_ok=True)
    (out / "image_list.txt").write_text("\n".join(stems) + "\n")
    yaml.safe_dump(cfg, open(out / "config_used.yaml", "w"), sort_keys=False)

    todo = [s for s in stems if not (sub_dir / f"{s}_damage_disaster_prediction.png").exists()]
    print(f"device={device} torch={torch.__version__} threads={torch.get_num_threads()}")
    print(f"{len(stems)} of {n_total} pairs ({len(stems) - len(todo)} already predicted) -> {out}")

    t0 = time.perf_counter()
    model = load_model(cfg, device) if todo else None
    load_s = time.perf_counter() - t0
    times = []
    for s in tqdm(todo, desc="inference", file=sys.stdout, mininterval=5):
        pre, post = read_rgb(data_dir / "images" / f"{s}_pre_disaster.png"), read_rgb(data_dir / "images" / f"{s}_post_disaster.png")
        t = time.perf_counter()
        loc, dam = predict(model, to_input(pre, post, mean, std), device, cfg["loc_threshold"])
        times.append(time.perf_counter() - t)
        cv2.imwrite(str(sub_dir / f"{s}_localization_disaster_prediction.png"), loc)
        cv2.imwrite(str(sub_dir / f"{s}_damage_disaster_prediction.png"), dam)

    # ---- scoring (from the saved PNGs, so the score is exactly what's on disk)
    total, per_image, per_dis = XviewScorer(), [], {}
    rows = []
    for s in stems:
        lp = cv2.imread(str(sub_dir / f"{s}_localization_disaster_prediction.png"), cv2.IMREAD_UNCHANGED)
        dp = cv2.imread(str(sub_dir / f"{s}_damage_disaster_prediction.png"), cv2.IMREAD_UNCHANGED)
        lt, dt = read_targets(data_dir, s)
        one = XviewScorer()
        one.add(lp, dp, lt, dt)
        total.merge(one)
        per_image.append(one)
        dis = s.rsplit("_", 1)[0]
        per_dis.setdefault(dis, XviewScorer()).merge(one)
        rows.append({"image": s, "disaster": dis, "gt_building_px": int((lt > 0).sum()),
                     "gt_damaged_px": int(((dt >= 2) & (dt <= 4)).sum()),
                     "gt_px_per_class": {n: int((dt == c).sum()) for c, n in DAMAGE_CLASSES.items()},
                     "localization_f1": one.loc.f1})
    res = total.result()
    ci = bootstrap_ci(per_image, n_boot=cfg["bootstrap"], seed=0) if cfg.get("bootstrap") else {}

    infer_s = float(np.sum(times)) if times else None
    summary = {
        "run": run, "model_id": cfg["model_id"], "n_pairs": len(stems), "n_pairs_total": n_total,
        "device": str(device), "torch": torch.__version__, "platform": platform.platform(),
        "metrics": res, "ci95_bootstrap_over_images": ci,
        "per_disaster": {d: {k: sc.result()[k] for k in ("score", "localization_f1", "damage_f1")}
                         | {"n_pairs": sum(r["disaster"] == d for r in rows)} for d, sc in sorted(per_dis.items())},
        "gt_px_per_class_in_sample": {n: sum(r["gt_px_per_class"][n] for r in rows) for n in DAMAGE_CLASSES.values()},
        "timing": None if not times else {
            "model_load_s": load_s, "pairs_timed": len(times), "inference_s_total": infer_s,
            "s_per_pair_mean": float(np.mean(times)), "s_per_pair_median": float(np.median(times)),
            "est_full_hold_hours": float(np.mean(times)) * n_total / 3600},
    }
    json.dump(summary, open(out / "metrics.json", "w"), indent=2)
    json.dump(rows, open(out / "per_image.json", "w"), indent=1)

    # ---- example panels: pairs with the most damaged-building pixels in the ground truth
    for r in sorted(rows, key=lambda r: (r["gt_damaged_px"], r["gt_building_px"]), reverse=True)[:cfg["n_examples"]]:
        s = r["image"]
        dp = cv2.imread(str(sub_dir / f"{s}_damage_disaster_prediction.png"), cv2.IMREAD_UNCHANGED)
        _, dt = read_targets(data_dir, s)
        save_panel(ex_dir / f"{s}.png", read_rgb(data_dir / "images" / f"{s}_pre_disaster.png"),
                   read_rgb(data_dir / "images" / f"{s}_post_disaster.png"), dp, dt,
                   f"{s}   localization F1 {r['localization_f1']:.3f}")

    print("\n=== xView2 metric on", run, "===")
    for k in ["score", "localization_f1", "damage_f1"] + [f"damage_f1_{n}" for n in DAMAGE_CLASSES.values()]:
        lo_hi = f"   95% CI [{ci[k][0]:.4f}, {ci[k][1]:.4f}]" if k in ci else ""
        print(f"{k:26s} {res[k]:.4f}{lo_hi}")
    if times:
        print(f"\nmodel load {load_s:.1f}s | {np.mean(times):.1f} s/pair (median {np.median(times):.1f}) "
              f"| est. full hold ({n_total} pairs): {np.mean(times) * n_total / 3600:.1f} h on {device}")
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
