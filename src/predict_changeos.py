"""Step 1 of the baseline: run ChangeOS (Swin-T, trained on xView2) on xBD image pairs and save predictions.

Only inference lives here. Scoring is in evaluate.py, pictures are in viz.py.
Preprocessing matches torchange's own xView2 evaluator: RGB, ImageNet mean/std, full 1024x1024 image, batch 1,
no test-time augmentation; building = probability > threshold; damage = argmax of 5 channels x building mask.
"""
from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from xbd import PredictionStore, read_pair

warnings.filterwarnings("ignore")
for name in ("httpx", "httpx2"):
    logging.getLogger(name).setLevel(logging.WARNING)


def pick_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(model_id: str, revision: str | None = None, device: torch.device | str = "cpu",
               weights: str | Path | None = None):
    """The pinned xBD ChangeOS; with weights, its fine-tuned parameters (a state_dict) are loaded on top."""
    from torchange.models.changeos import ChangeOS
    model = ChangeOS.from_pretrained(model_id, revision=revision)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval()


def to_input(pre_rgb: np.ndarray, post_rgb: np.ndarray, mean, std) -> torch.Tensor:
    """Two HxWx3 uint8 RGB images -> (1, 6, H, W) normalised float tensor (pre channels first)."""
    mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    x = np.concatenate([pre_rgb, post_rgb], axis=2).astype(np.float32) / 255.0
    x = (x - np.tile(mean, 2)) / np.tile(std, 2)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


@torch.inference_mode()
def predict_raw(model, pre_rgb, post_rgb, cfg: dict, device) -> tuple[np.ndarray, np.ndarray]:
    """Returns (building probability x 255, damage argmax 0-4 not cut to buildings) as HxW uint8."""
    out = model(to_input(pre_rgb, post_rgb, cfg["mean"], cfg["std"]).to(device))
    prob = (out["t1_semantic_prediction"][0, 0] * 255).round().to(torch.uint8)
    dmg_raw = out["change_prediction"][0].argmax(0).to(torch.uint8)
    return prob.cpu().numpy(), dmg_raw.cpu().numpy()


def predict_pair(model, pre_rgb, post_rgb, cfg: dict, device) -> tuple[np.ndarray, np.ndarray]:
    """Returns (localization 0/1, damage 0-4) as HxW uint8 masks."""
    out = model(to_input(pre_rgb, post_rgb, cfg["mean"], cfg["std"]).to(device))
    loc = out["t1_semantic_prediction"][0, 0] > cfg["loc_threshold"]
    dmg = out["change_prediction"][0].argmax(0) * loc          # single-map constraint
    return loc.to(torch.uint8).cpu().numpy(), dmg.to(torch.uint8).cpu().numpy()


def predict(stems: list[str], data_dir: Path, store: PredictionStore, cfg: dict, device: str = "auto") -> dict:
    """Predict every stem that the store doesn't have yet (so it resumes after an interruption).
    Pass a RawPredictionStore to save probabilities instead of thresholded masks.
    Returns timing info: seconds per pair and model load time."""
    from xbd import RawPredictionStore
    pair_fn = predict_raw if isinstance(store, RawPredictionStore) else predict_pair
    todo = [s for s in stems if not store.has(s)]
    print(f"{len(stems) - len(todo)} of {len(stems)} pairs already predicted, {len(todo)} to go -> {store.run_dir}")
    if not todo:
        return {"pairs_predicted": 0}
    dev = pick_device(device)
    t0 = time.perf_counter()
    model = load_model(cfg["model_id"], cfg.get("model_revision"), dev, cfg.get("weights"))
    load_s = time.perf_counter() - t0
    times = []
    for s in tqdm(todo, desc="predicting", mininterval=5):
        pre, post = read_pair(data_dir, s)
        t = time.perf_counter()
        loc, dmg = pair_fn(model, pre, post, cfg, dev)
        times.append(time.perf_counter() - t)
        store.write(s, loc, dmg)
    return {"device": str(dev), "torch": torch.__version__, "model_load_s": load_s, "pairs_predicted": len(times),
            "s_per_pair_mean": float(np.mean(times)), "s_per_pair_median": float(np.median(times))}
