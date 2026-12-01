"""Fine-tune the xBD-trained ChangeOS on BRIGHT Turkey training towns.

Starts from the same pinned xBD model as the baseline, trains on random crops of the training towns only, and
saves model_finetuned.pt (a plain state_dict). Meant for a GPU (Kaggle); runs on CPU for a smoke test.

Labels: building = pre target > 0; damage = post target (0 bg, 1 intact, 2 damaged, 3 destroyed).
The model keeps its 5 xBD damage outputs. For the loss, minor + major probabilities are added together into one
"damaged" probability, so BRIGHT's "damaged" class is learned without having to split it into minor/major, and
predictions are read exactly like the baseline (argmax, minor/major -> damaged).

Usage: python src/finetune_changeos.py [--config configs/finetune_bright.yaml] [--data-dir D --tiles T --out-dir O]
       [--iterations N --batch-size B --crop C --workers W]  (overrides, e.g. for a quick CPU test)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_changeos import load_model, to_input  # noqa: E402
from xbd import read_pair, read_targets  # noqa: E402


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config(path) -> dict:
    """YAML config; 'extends: other.yaml' loads that one first and overrides it (nested dicts merged)."""
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    parent = cfg.pop("extends", None)
    if not parent:
        return cfg

    def merge(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return out
    return merge(load_config(resolve(parent)), cfg)


FOCUS_CLASSES = {"any_damage": (2, 3), "damaged": (2,), "destroyed": (3,)}


def crop_focus(cfg: dict, tiles: pd.DataFrame) -> list[tuple[float, tuple, list[str]]]:
    """[(probability, label classes to centre on, tiles that have them)]. Run 1 used damage_crop_prob only."""
    spec = cfg.get("crop_focus") or {"any_damage": cfg.get("damage_crop_prob", 0)}
    has = {"any_damage": tiles.px_damaged + tiles.px_destroyed > 0, "damaged": tiles.px_damaged > 0,
           "destroyed": tiles.px_destroyed > 0}
    return [(p, FOCUS_CLASSES[k], tiles.stem[has[k]].tolist()) for k, p in spec.items() if p > 0]


# ---------------------------------------------------------------- data
class TileCrops(torch.utils.data.Dataset):
    """Item i = one random crop. The random choices depend only on (seed, i), so a run is reproducible whatever the
    number of workers, and resuming at iteration k continues with exactly the crops a full run would have used."""

    def __init__(self, data_dir: Path, stems: list[str], focus: list, cfg: dict, base: dict,
                 n_items: int, offset: int = 0):
        self.d, self.stems, self.focus = Path(data_dir), stems, [f for f in focus if f[2]]
        self.c, self.base, self.n, self.offset = cfg["crop"], base, n_items, offset
        self.aug, self.seed = cfg["augment"], cfg["seed"]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.offset + i])
        classes, pool = None, self.stems
        if self.focus:                     # with probability p, centre the crop on a pixel of these classes
            u, acc = rng.random(), 0.0
            for p, cls, stems in self.focus:
                acc += p
                if u < acc:
                    classes, pool = cls, stems
                    break
        s = pool[rng.integers(len(pool))]
        pre, post = read_pair(self.d, s)
        loc, dmg = read_targets(self.d, s)
        dmg = dmg.copy()
        dmg[post.max(axis=2) == 0] = 255                     # no post image there: ignore for the damage loss
        H, W = loc.shape
        c = self.c
        ys, xs = np.nonzero(np.isin(dmg, classes)) if classes else ((), ())
        if len(ys):
            k = rng.integers(len(ys))
            jitter = rng.integers(-c // 4, c // 4 + 1, size=2)
            y0 = int(np.clip(ys[k] - c // 2 + jitter[0], 0, H - c))
            x0 = int(np.clip(xs[k] - c // 2 + jitter[1], 0, W - c))
        else:
            y0, x0 = int(rng.integers(H - c + 1)), int(rng.integers(W - c + 1))
        crop = [a[y0:y0 + c, x0:x0 + c] for a in (pre, post, loc, dmg)]
        if self.aug.get("flip_rot"):
            k, flip = int(rng.integers(4)), rng.random() < 0.5
            crop = [np.rot90(a, k, axes=(0, 1)) for a in crop]
            if flip:
                crop = [a[:, ::-1] for a in crop]
        pre, post, loc, dmg = (np.ascontiguousarray(a) for a in crop)
        j = self.aug.get("color_jitter", 0)
        if j:
            pre, post = (self._jitter(im, rng, j) for im in (pre, post))
        x = to_input(pre, post, self.base["mean"], self.base["std"])[0]
        return x, torch.from_numpy((loc > 0).astype(np.float32)), torch.from_numpy(dmg.astype(np.int64))

    @staticmethod
    def _jitter(img, rng, j):
        img = img.astype(np.float32)
        m = img.mean()
        img = (img - m) * (1 + rng.uniform(-j, j)) + m * (1 + rng.uniform(-j, j))
        return np.clip(img, 0, 255)


# ---------------------------------------------------------------- model + loss
class Logits(nn.Module):
    """ChangeOS without its built-in loss: returns (building logit B x 1 x H x W, damage logits B x 5 x H x W)."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        import torchange as tc
        t1, st = self.m.decoder(*tc.bitemporal_forward(self.m.encoder, x))
        return self.m.head.loc_cls(t1), self.m.head.dam_cls(st)


def merged_log_probs(dam_logit):
    """5 xBD classes -> 4 BRIGHT classes (bg, intact, damaged = minor + major, destroyed), as log-probabilities."""
    lp = dam_logit.float().log_softmax(1)
    return torch.cat([lp[:, :2], torch.logsumexp(lp[:, 2:4], 1, keepdim=True), lp[:, 4:5]], 1)


def compute_losses(loc_logit, dam_logit, loc, dmg, w: dict) -> dict:
    s = loc_logit[:, 0].float()
    p = s.sigmoid()
    out = {"loc_bce": F.binary_cross_entropy_with_logits(s, loc),
           "loc_dice": 1 - (2 * (p * loc).sum() + 1) / (p.sum() + loc.sum() + 1)}
    lp = merged_log_probs(dam_logit)
    cw = w.get("_class_weights")
    out["dmg_ce"] = F.nll_loss(lp, dmg, ignore_index=255, weight=None if cw is None else cw.to(lp.device))
    valid = (dmg != 255)[:, None].float()
    q = lp.exp() * valid
    oh = F.one_hot(dmg.clamp(max=3), 4).permute(0, 3, 1, 2).float() * valid
    inter, den, present = (q * oh).sum((0, 2, 3)), q.sum((0, 2, 3)) + oh.sum((0, 2, 3)), oh.sum((0, 2, 3)) > 0
    out["dmg_dice"] = (1 - (2 * inter + 1) / (den + 1))[present].mean()
    out["total"] = sum(w[k] * out[k] for k in ("loc_bce", "loc_dice", "dmg_ce", "dmg_dice"))
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/finetune_bright.yaml"))
    for k in ("data-dir", "tiles", "out-dir"):
        ap.add_argument(f"--{k}")
    for k in ("iterations", "batch-size", "crop", "workers"):
        ap.add_argument(f"--{k}", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    for k in ("data_dir", "tiles", "out_dir", "iterations", "batch_size", "crop", "workers"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    base = yaml.safe_load(open(resolve(cfg["base_config"]), encoding="utf-8"))
    data, out = resolve(cfg["data_dir"]), resolve(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    # training tiles: whole training towns only, never a test town
    tiles = pd.read_csv(resolve(cfg["tiles"]))
    assert not set(cfg["train_cities"]) & set(cfg["test_cities"]), "a test town is in train_cities"
    tiles = tiles[tiles.city.isin(cfg["train_cities"]) & (tiles.post_status == "ok")]
    tiles = tiles[[(data / "images" / f"{s}_post_disaster.tif").exists() for s in tiles.stem]]
    stems = tiles.stem.tolist()
    focus = crop_focus(cfg, tiles)
    damage_stems = tiles.stem[(tiles.px_damaged + tiles.px_destroyed) > 0].tolist()
    print(f"{len(stems)} training tiles ({len(damage_stems)} with damage) from {sorted(tiles.city.unique())}")
    print("crop focus:", [(p, cls, len(s)) for p, cls, s in focus], "| damage class weights:",
          cfg.get("dmg_class_weights"))
    loss_w = dict(cfg["loss"])
    if cfg.get("dmg_class_weights"):        # [background, intact, damaged, destroyed] in the cross-entropy
        loss_w["_class_weights"] = torch.tensor(cfg["dmg_class_weights"], dtype=torch.float32)

    torch.manual_seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    model = load_model(base["model_id"], base.get("model_revision"), dev)

    def set_train():
        model.train()
        if cfg.get("freeze_bn"):        # keep xBD's BatchNorm statistics: a few crops per GPU give noisy ones
            for m in model.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()

    set_train()
    net = Logits(model)
    if n_gpu > 1:
        net = nn.DataParallel(net)
    enc = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc, "lr": cfg["lr"] * cfg["encoder_lr_mult"]},
                             {"params": rest, "lr": cfg["lr"]}], weight_decay=cfg["weight_decay"])
    iters, warm = cfg["iterations"], min(cfg["warmup_iters"], cfg["iterations"] // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else max(0.0, 1 - (i - warm) / max(1, iters - warm)) ** 0.9)
    use_amp = cfg["amp"] and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["it"]
        print(f"resuming at iteration {start}")
    if start >= iters:
        print("already finished")
        return

    bs = cfg["batch_size"]
    ds = TileCrops(data, stems, focus, cfg, base, n_items=(iters - start) * bs, offset=start * bs)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, drop_last=True,
                                         num_workers=cfg["workers"], pin_memory=dev.type == "cuda",
                                         persistent_workers=cfg["workers"] > 0)
    log_path = out / "log.csv"
    hist, t0, it = [], time.time(), start

    def save_last():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "it": it}, last)

    for x, loc, dmg in loader:
        x, loc, dmg = x.to(dev, non_blocking=True), loc.to(dev, non_blocking=True), dmg.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            loc_logit, dam_logit = net(x)
        losses = compute_losses(loc_logit, dam_logit, loc, dmg, loss_w)
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses["total"]).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        it += 1
        hist.append({k: float(v) for k, v in losses.items()})
        if it % cfg["log_every"] == 0 or it == iters:
            row = {"it": it, **pd.DataFrame(hist).mean().round(4).to_dict(), "lr": opt.param_groups[1]["lr"],
                   "s_per_it": round((time.time() - t0) / len(hist), 3)}
            pd.DataFrame([row]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
            eta = (iters - it) * row["s_per_it"] / 60
            print(f"it {it}/{iters}  loss {row['total']:.3f} (dmg_ce {row['dmg_ce']:.3f})  "
                  f"{row['s_per_it']:.2f} s/it  ~{eta:.0f} min left", flush=True)
            hist, t0 = [], time.time()
        if it % cfg["save_every"] == 0 and it < iters:
            save_last()
    save_last()

    torch.save(model.state_dict(), out / "model_finetuned.pt")
    info = {"config": cfg, "base": base, "train_tiles": len(stems), "damage_tiles": len(damage_stems),
            "torch": torch.__version__, "gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)]}
    json.dump(info, open(out / "train_info.json", "w"), indent=2)
    print(f"done -> {out / 'model_finetuned.pt'}")


if __name__ == "__main__":
    main()
