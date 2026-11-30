"""Run the fine-tuning on Kaggle's free GPU, from this laptop.

  python src/kaggle_package.py build          stage the uploads in data/kaggle_upload/ (hard links, no extra space)
  python src/kaggle_package.py upload-data    private dataset <user>/levant-bright-train  (training towns only)
  python src/kaggle_package.py upload-code    private dataset <user>/levant-code          (src/ + configs/)
  python src/kaggle_package.py push           start the training kernel on a GPU
  python src/kaggle_package.py status         is it still running?
  python src/kaggle_package.py download       fetch model_finetuned.pt + log into outputs/finetune_bright

Needs the Kaggle API key in ~/.kaggle/access_token. Test towns (antakya, islahiye, malatya) are never uploaded:
build refuses if any of their tiles would end up in the package.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data/kaggle_upload"
DATA_SLUG, CODE_SLUG, KERNEL_SLUG = "levant-bright-train", "levant-code", "levant-changeos-finetune"
ACCELERATOR = "NvidiaTeslaT4"          # Kaggle "GPU T4 x2"


def kaggle(*args, check=True):
    print(">", "kaggle", *args, flush=True)
    return subprocess.run([sys.executable, "-m", "kaggle", *args], check=check)


def username() -> str:
    out = subprocess.run([sys.executable, "-m", "kaggle", "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("Kaggle key not found: put it in ~/.kaggle/access_token")


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build(cfg: dict, user: str):
    data = ROOT / cfg["data_dir"]
    tiles = pd.read_csv(ROOT / cfg["tiles"])
    train = tiles[tiles.city.isin(cfg["train_cities"]) & (tiles.post_status == "ok")]
    assert not train.city.isin(cfg["test_cities"]).any(), "test town in the upload"

    d = STAGE / "train_data"
    for sub in ("images", "targets"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    keep = set()
    for s in train.stem:
        for name, sub in ((f"{s}_pre_disaster.tif", "images"), (f"{s}_post_disaster.tif", "images"),
                          (f"{s}_pre_disaster_target.png", "targets"), (f"{s}_post_disaster_target.png", "targets")):
            link_or_copy(data / sub / name, d / sub / name)
            keep.add(f"{sub}/{name}")
    for sub in ("images", "targets"):                     # drop anything left from an older build
        for f in (d / sub).iterdir():
            if f"{sub}/{f.name}" not in keep:
                f.unlink()
    train.to_csv(d / "tiles.csv", index=False)
    test_stems = set(tiles.stem[tiles.city.isin(cfg["test_cities"])])
    assert not any(f.name.split("_pre")[0].split("_post")[0] in test_stems for f in (d / "images").iterdir())
    json.dump({"title": "Levant BRIGHT train", "id": f"{user}/{DATA_SLUG}",
               "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}, open(d / "dataset-metadata.json", "w"), indent=2)

    c = STAGE / "code"
    if c.exists():
        shutil.rmtree(c)
    (c / "src").mkdir(parents=True)
    (c / "configs").mkdir()
    for f in (ROOT / "src").glob("*.py"):
        shutil.copy2(f, c / "src" / f.name)
    for f in (ROOT / "configs").glob("*.yaml"):
        shutil.copy2(f, c / "configs" / f.name)
    json.dump({"title": "Levant code", "id": f"{user}/{CODE_SLUG}", "licenses": [{"name": "other"}]},
              open(c / "dataset-metadata.json", "w"), indent=2)

    k = STAGE / "kernel"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "kaggle/run_finetune.py", k / "run_finetune.py")
    json.dump({"id": f"{user}/{KERNEL_SLUG}", "title": "Levant ChangeOS finetune", "code_file": "run_finetune.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
               "enable_internet": True, "machine_shape": ACCELERATOR,
               "dataset_sources": [f"{user}/{DATA_SLUG}", f"{user}/{CODE_SLUG}"],
               "competition_sources": [], "kernel_sources": []}, open(k / "kernel-metadata.json", "w"), indent=2)
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
    print(f"staged {len(train)} tiles from {sorted(train.city.unique())} ({size:.2f} GB) + code + kernel in {STAGE}")


def upload(folder: Path, slug: str, user: str, note: str):
    exists = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "status", f"{user}/{slug}"],
                            capture_output=True, text=True)
    if exists.returncode == 0 and "ready" in exists.stdout.lower():
        kaggle("datasets", "version", "-p", str(folder), "-m", note, "-r", "zip")
    else:
        kaggle("datasets", "create", "-p", str(folder), "-r", "zip")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "upload-data", "upload-code", "push", "status", "download"])
    ap.add_argument("--config", default=str(ROOT / "configs/finetune_bright.yaml"))
    ap.add_argument("-m", "--message", default="update")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    user = username()
    if a.step == "build":
        build(cfg, user)
    elif a.step == "upload-data":
        upload(STAGE / "train_data", DATA_SLUG, user, a.message)
    elif a.step == "upload-code":
        upload(STAGE / "code", CODE_SLUG, user, a.message)
    elif a.step == "push":
        kaggle("kernels", "push", "-p", str(STAGE / "kernel"), "--accelerator", ACCELERATOR)
    elif a.step == "status":
        kaggle("kernels", "status", f"{user}/{KERNEL_SLUG}")
    elif a.step == "download":
        out = ROOT / "outputs/kaggle"          # the kernel writes finetune_bright/ -> outputs/kaggle/finetune_bright/
        out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{user}/{KERNEL_SLUG}", "-p", str(out), "-o")


if __name__ == "__main__":
    main()
