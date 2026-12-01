"""Kaggle kernel: fine-tune ChangeOS on the BRIGHT training towns, then predict the test towns.

Pushed by `python src/kaggle_package.py push --config <run config>`, which fills in RUN below. Kaggle mounts the
private datasets under /kaggle/input: the code (src/ + configs/) and the BRIGHT tiles (images/, targets/, tiles.csv;
test towns are images only). Everything is written to /kaggle/working/<run_name>/, which
`python src/kaggle_package.py download --config <run config>` fetches afterwards.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

RUN = json.loads(r'''__RUN__''')
INPUT, WORK, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/kaggle/tmp")
OUT = WORK / RUN["run_name"]

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchange==0.0.4", "ever-beta==0.6.1"], check=True)
code = next(INPUT.rglob("finetune_changeos.py")).parents[1]
print("code:", code)

# merge the mounted datasets into one folder of links: TMP/data/{images,targets}, tiles.csv
data = TMP / "data"
for sub in ("images", "targets"):
    (data / sub).mkdir(parents=True, exist_ok=True)
tables = []
for tiles in INPUT.rglob("tiles.csv"):
    if not (tiles.parent / "images").is_dir():
        continue
    tables.append(pd.read_csv(tiles))
    for sub in ("images", "targets"):
        if (tiles.parent / sub).is_dir():
            for f in (tiles.parent / sub).iterdir():
                if not (data / sub / f.name).exists():
                    os.symlink(f, data / sub / f.name)
pd.concat(tables).drop_duplicates("stem").to_csv(data / "tiles.csv", index=False)
print("data:", len(list((data / "images").iterdir())), "images,", len(list((data / "targets").iterdir())), "targets")


def run(*args):
    print(">", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


# 1. train
run(code / "src/finetune_changeos.py", "--config", code / RUN["config"], "--data-dir", data,
    "--tiles", data / "tiles.csv", "--out-dir", OUT)
(OUT / "last.pt").unlink(missing_ok=True)          # resume file, not needed in the output


# 2. predict the test towns (raw outputs: building probability + damage class), scored later on the laptop
def predict(cities, weights, raw_dir):
    if not cities:
        return
    cfg = {"base_config": "configs/changeos_baseline.yaml", "data_dir": str(data), "tiles": str(data / "tiles.csv"),
           "cities": cities, "raw_run": str(raw_dir), "out_dir": str(raw_dir.parent / (raw_dir.name + "_run")),
           "xbd_raw_run": None, "bootstrap": 0}
    if weights:
        cfg["weights"] = str(weights)
    path = TMP / f"eval_{raw_dir.name}.json"           # JSON is valid YAML
    path.write_text(json.dumps(cfg))
    run(code / "src/run_bright_baseline.py", "--config", path, "--predict-only")


predict(RUN["eval_cities"], OUT / "model_finetuned.pt", OUT / "raw")
predict(RUN["baseline_cities"], None, OUT / "raw_xbd")
print("all done")
