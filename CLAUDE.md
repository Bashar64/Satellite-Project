# Satellite Damage Assessment: fine-tuning a building-damage model

## Goal
Show that an xView2 damage model trained on global disasters fails on a new earthquake (Turkey 2023), fine-tune it on local data, measure the improvement, and ship a dashboard on Vercel.

## Data
- xBD (xView2): base model and reference score
- **Main dataset: BRIGHT, Turkey 2023 earthquake** (Hugging Face Kullervo/BRIGHT, CC-BY-SA labels; Chen et al. 2025, ESSD).
  Expert building-damage rasters, 3 classes: intact / damaged / destroyed (= xBD no-damage / minor+major / destroyed).
  1,114 tiles of 1024x1024 at ~0.3 m in 7 cities: Antakya, Kahramanmaras, Adiyaman, Malatya, Osmaniye, Islahiye, Gaziantep.
  - Pre-event optical image: from BRIGHT. Post-event: BRIGHT only has SAR, so the post optical image is taken from
    Maxar Open Data (Kahramanmaras-turkey-earthquake-23), the best covering acquisition per tile, aligned to the pre image.
  - Antakya (hardest-hit city) is the main test town; never train on it.
  - Islahiye has near-nadir post imagery (6 deg): report it separately as the clean-imagery check.
  - Malatya: every post image is snow-covered; never in the main test. Runs 1-2 leave it out ("hard case" test only);
    from run 3 (configs/finetune_bright_malatya.yaml) it is a training town, by user decision (more damaged examples).
  - Before/after viewing angles differ (roof of a 15 m building moves ~12 m median, xBD ~9 m); tile quality is in tiles.csv.
- Syria 2023 (A'zaz, Jindires): kept only as a small extra test. Maxar post imagery covers ~130 UNOSAT damage points;
  UNOSAT points are damaged-only, binary and noisy. Al Bab and Jableh have no Maxar post imagery. Skip Idlib City.
- Beirut 2020: dropped for now. Maxar no longer hosts the 2020 post-event imagery; BRIGHT Beirut has only SAR after.
- Footprints (Syria only): OSM (Geofabrik), Microsoft Global ML Building Footprints

## Environment
Conda env: satellite-project (Python 3.11). Windows, PowerShell.

## Rules
- Split by whole town, never by random tiles
- Syria labels are binary (damaged / not damaged) and noisy
- BRIGHT has 3 damage classes; compare with xBD models by merging minor + major into "damaged"
- Every pipeline step must be reproducible from configs/
- Never commit data, imagery or model weights to git. One exception (user decision): dashboard/public/data numbers and
  map GeoJSON are committed so Vercel can build from GitHub; its before/after photos (public/data/examples/) are not
- After each phase, stop and show me results before continuing

## Stack
Python, PyTorch, rasterio, geopandas, leafmap. Dashboard: Next.js, MapLibre, PMTiles, Tailwind, Recharts.