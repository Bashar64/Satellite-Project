# Satellite Damage Assessment: fine-tuning a building-damage model

A building-damage model trained on global disasters (xView2 / xBD) is tested on the 2023 Turkey earthquake,
then fine-tuned on local data. The test city, Antakya, is never used for training.

| Antakya, 13,549 buildings | F1 (95% range) | Damaged buildings found | Correct when it flags damage |
|---|---|---|---|
| Original model (xBD only) | 0.19 | 12% | 46% |
| Fine-tuned (this project) | **0.43** (0.36–0.48) | **31%** | **70%** |

On the same buildings, fine-tuning adds +0.24 F1 (95% range +0.17 to +0.30). For comparison, the original model scores 0.86 F1 on
xBD's own test images. That gap is the starting point of this project.

The result is useful for triage but is not a finished tool: the fine-tuned model still misses about two thirds of the damaged buildings.

## Data

- **Damage labels:** [BRIGHT](https://huggingface.co/datasets/Kullervo/BRIGHT) (Chen et al. 2025, ESSD), CC BY-SA 4.0.
  - Expert labels for each building: intact / damaged / destroyed.
  - 7 Turkish towns.
- **Imagery:**
  - Before the earthquake: from BRIGHT.
  - After the earthquake: [Maxar Open Data](https://www.maxar.com/open-data) (CC BY-NC 4.0), aligned to the before image.
- **Base model:** [ChangeOS](https://github.com/Z-Zheng/pytorch-change-models) trained on [xBD](https://xview2.org).

### How the towns are used

| Role | Towns |
|---|---|
| Training | Adıyaman, Kahramanmaraş, Osmaniye, Gaziantep, and Malatya (from run 3) |
| Main test | Antakya |
| Clean-imagery check | Islahiye (near-vertical after-image) |

The data is split **by whole town, never by random tiles**, so the test buildings come from a city the model never saw.
Scoring is done per building: "damaged" means damaged or destroyed, against "not damaged". Every number comes with a bootstrap 95% range.

No data, imagery or model weights are stored in this repo. Each step rebuilds them from `configs/`.

## Layout

```
configs/     one YAML per pipeline step (every run is reproducible from these)
src/         pipeline: data prep, alignment, prediction, scoring, fine-tuning, dashboard export
kaggle/      training entry point run on a Kaggle GPU
notebooks/   01 xBD baseline · 02 building-level scoring · 03 fine-tuning results
dashboard/   Next.js + MapLibre + Recharts results site
```

## Reproduce

```bash
conda create -n satellite-project python=3.11
conda activate satellite-project
pip install -r requirements.txt

python src/bright_prepare.py                                        # download BRIGHT, fetch and align Maxar after-images
python src/run_bright_baseline.py                                   # score the original xBD model
python src/kaggle_package.py build                                  # then upload-data / upload-code (see the script's header)
python src/kaggle_package.py push --config configs/finetune_bright_malatya.yaml       # fine-tune on a Kaggle GPU
python src/kaggle_package.py download --config configs/finetune_bright_malatya.yaml
python src/run_bright_baseline.py --config configs/changeos_bright_malatya.yaml --skip-predict
python src/export_dashboard.py                                      # write dashboard/public/data
```

To run the dashboard:

```bash
cd dashboard
npm install
npm run dev
```

## Limitations

- **One training seed per run.** Run 3 changed two things at once (training focus and an extra town).
- **Mismatched viewing angles.** The before and after photos are taken from different angles, so tall buildings appear shifted between them.
- **No snow-free images for Malatya.** All of its after-images are snow-covered, so it is not used as a test town.
- **Only one model family compared** (ChangeOS).

## Credits

- Damage labels: BRIGHT (CC BY-SA 4.0).
- Imagery: Maxar Open Data Program (CC BY-NC 4.0), also shown in the notebook figures.
- xBD dataset (CC BY-NC-SA 4.0).
- Base map: OpenFreeMap, © OpenMapTiles, © OpenStreetMap contributors.
