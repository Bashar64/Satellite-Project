"""Run fine-tuning on Kaggle's free GPU, from this laptop.

  python src/kaggle_package.py build                       stage uploads in data/kaggle_upload/ (hard links)
  python src/kaggle_package.py upload-data --dataset NAME  private dataset <user>/NAME (configs/kaggle_upload.yaml)
  python src/kaggle_package.py upload-code                 private dataset <user>/levant-code (src/ + configs/)
  python src/kaggle_package.py push     --config RUN.yaml  start that training run on a GPU (+ test predictions)
  python src/kaggle_package.py status   --config RUN.yaml  is it still running?
  python src/kaggle_package.py download --config RUN.yaml  fetch its outputs into outputs/kaggle/<run_name>/

Needs the Kaggle API key in ~/.kaggle/access_token. Expert labels are uploaded only for the towns listed under
labels_for in configs/kaggle_upload.yaml; test towns go up as images only.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune_changeos import load_config  # noqa: E402

STAGE = ROOT / "data/kaggle_upload"
CODE_SLUG = "levant-code"
ACCELERATOR = "NvidiaTeslaT4"          # Kaggle "GPU T4 x2"
LABEL_COLUMNS = ["px_intact", "px_damaged", "px_destroyed", "n_intact", "n_damaged", "n_destroyed"]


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


def build_dataset(name: str, spec: dict, user: str):
    bright = load_config(ROOT / "configs/finetune_bright.yaml")
    data = ROOT / bright["data_dir"]
    tiles = pd.read_csv(ROOT / bright["tiles"])
    tiles = tiles[tiles.city.isin(spec["cities"]) & (tiles.post_status == "ok")].copy()
    labelled = tiles.city.isin(spec["labels_for"])
    tiles.loc[~labelled, LABEL_COLUMNS] = None           # no label statistics of test towns either
    d = STAGE / name
    keep = set()
    for s, lab in zip(tiles.stem, labelled):
        files = [("images", f"{s}_pre_disaster.tif"), ("images", f"{s}_post_disaster.tif")]
        if lab:
            files += [("targets", f"{s}_pre_disaster_target.png"), ("targets", f"{s}_post_disaster_target.png")]
        for sub, f in files:
            (d / sub).mkdir(parents=True, exist_ok=True)
            link_or_copy(data / sub / f, d / sub / f)
            keep.add(f"{sub}/{f}")
    for sub in ("images", "targets"):                    # drop anything left from an older build
        for f in (d / sub).iterdir() if (d / sub).exists() else []:
            if f"{sub}/{f.name}" not in keep:
                f.unlink()
    tiles.to_csv(d / "tiles.csv", index=False)
    json.dump({"title": spec["title"], "id": f"{user}/{name}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]},
              open(d / "dataset-metadata.json", "w"), indent=2)
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
    print(f"{name}: {len(tiles)} tiles from {sorted(tiles.city.unique())}, labels for "
          f"{sorted(tiles.city[labelled].unique())} ({size:.2f} GB)")


def build_code(user: str):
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


def kernel_slug(cfg: dict) -> str:
    return "levant-changeos-finetune" if "run_name" not in cfg else f"levant-ft-{cfg['run_name'].replace('_', '-')}"


def build_kernel(config: Path, cfg: dict, user: str, datasets: list[str]) -> Path:
    k = STAGE / f"kernel_{cfg['run_name']}"
    k.mkdir(parents=True, exist_ok=True)
    ev = cfg.get("kaggle_eval", {})
    run = {"config": config.resolve().relative_to(ROOT).as_posix(), "run_name": cfg["run_name"],
           "eval_cities": ev.get("cities", []), "baseline_cities": ev.get("baseline_cities", [])}
    src = (ROOT / "kaggle/run_finetune.py").read_text(encoding="utf-8")
    (k / "run_finetune.py").write_text(src.replace("__RUN__", json.dumps(run)), encoding="utf-8")
    json.dump({"id": f"{user}/{kernel_slug(cfg)}", "title": kernel_slug(cfg), "code_file": "run_finetune.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
               "enable_internet": True, "machine_shape": ACCELERATOR,
               "dataset_sources": [f"{user}/{d}" for d in datasets] + [f"{user}/{CODE_SLUG}"],
               "competition_sources": [], "kernel_sources": []}, open(k / "kernel-metadata.json", "w"), indent=2)
    return k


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
    ap.add_argument("--config", default=str(ROOT / "configs/finetune_bright_partial.yaml"))
    ap.add_argument("--dataset")
    ap.add_argument("-m", "--message", default="update")
    a = ap.parse_args()
    up = yaml.safe_load(open(ROOT / "configs/kaggle_upload.yaml", encoding="utf-8"))["datasets"]
    user = username()
    cfg = load_config(a.config)
    if a.step == "build":
        for name, spec in up.items():
            build_dataset(name, spec, user)
        build_code(user)
    elif a.step == "upload-data":
        upload(STAGE / a.dataset, a.dataset, user, a.message)
    elif a.step == "upload-code":
        upload(STAGE / "code", CODE_SLUG, user, a.message)
    elif a.step == "push":
        k = build_kernel(Path(a.config), cfg, user, list(up))
        kaggle("kernels", "push", "-p", str(k), "--accelerator", ACCELERATOR)
    elif a.step == "status":
        kaggle("kernels", "status", f"{user}/{kernel_slug(cfg)}")
    elif a.step == "download":
        out = ROOT / "outputs/kaggle"
        out.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, 9):     # the listing comes in pages of signed links that can fail midway;
            r = kaggle("kernels", "output", f"{user}/{kernel_slug(cfg)}", "-p", str(out), "-q", check=False)
            if r.returncode == 0:       # no -o: files already here are skipped, so a retry resumes
                return
            print(f"download stopped (attempt {attempt}), resuming", flush=True)
        raise SystemExit("download kept failing; run the same command again later")


if __name__ == "__main__":
    main()
