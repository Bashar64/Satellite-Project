"""Kaggle kernel: fine-tune ChangeOS on the BRIGHT training towns.

Pushed by `kaggle kernels push` (see src/kaggle_package.py). Kaggle mounts two private datasets under /kaggle/input:
the code (src/ + configs/) and the training data (images/, targets/, tiles.csv). Results go to /kaggle/working,
which `kaggle kernels output` downloads afterwards.
"""
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
TMP = Path("/kaggle/tmp")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchange==0.0.4", "ever-beta==0.6.1"], check=True)

code = next(INPUT.rglob("finetune_changeos.py")).parents[1]          # .../src/finetune_changeos.py -> repo root
print("code:", code)


def find_data():
    for tiles in INPUT.rglob("tiles.csv"):
        if (tiles.parent / "images").is_dir():
            return tiles.parent
    return None


data = find_data()
if data is None:                       # uploaded as archives that Kaggle did not unpack: unpack them
    TMP.mkdir(parents=True, exist_ok=True)
    for arc in list(INPUT.rglob("*.zip")) + list(INPUT.rglob("*.tar")):
        print("unpacking", arc)
        (zipfile.ZipFile(arc) if arc.suffix == ".zip" else tarfile.open(arc)).extractall(TMP)
    for f in INPUT.rglob("tiles.csv"):
        (TMP / "tiles.csv").write_bytes(f.read_bytes())
    data = TMP
    if not (data / "images").is_dir():
        sub = next(p.parent for p in TMP.rglob("images") if p.is_dir())
        data = sub
        if not (data / "tiles.csv").exists():
            (data / "tiles.csv").write_bytes((TMP / "tiles.csv").read_bytes())
print("data:", data, "| images:", len(list((data / "images").glob("*.tif"))))

subprocess.run([sys.executable, str(code / "src/finetune_changeos.py"),
                "--config", str(code / "configs/finetune_bright.yaml"),
                "--data-dir", str(data), "--tiles", str(data / "tiles.csv"),
                "--out-dir", str(WORK / "finetune_bright")], check=True)
(WORK / "finetune_bright" / "last.pt").unlink(missing_ok=True)      # resume file, not needed in the output
