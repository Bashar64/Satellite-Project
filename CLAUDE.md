# Levant Building Damage Assessment

## Goal
Show that xView2 damage models fail on Levant buildings, fine-tune on local data, measure the improvement, and ship a dashboard on Vercel.

## Data
- xBD (xView2): base model and reference score
- Syria 2023 earthquake: Maxar Open Data (collection Kahramanmaras-turkey-earthquake-23) + UNOSAT damage labels from HDX for Jindires, Al Bab, A'zaz, Jableh. Skip Idlib City.
- Beirut 2020 explosion: Maxar Open Data + Ecopia footprints, labeled by me
  - Label scheme: xBD 4 classes (no-damage / minor-damage / major-damage / destroyed), one label per footprint, based on what is visible in the imagery. Collapse to binary only when comparing with Syria.
- Footprints: OSM (Geofabrik), Microsoft Global ML Building Footprints as backup

## Environment
Conda env: satellite-project (Python 3.11). Windows, PowerShell.

## Rules
- Split by whole town, never by random tiles
- Syria labels are binary (damaged / not damaged) and noisy
- Every pipeline step must be reproducible from configs/
- Never commit data, imagery or model weights to git
- After each phase, stop and show me results before continuing

## Stack
Python, PyTorch, rasterio, geopandas, leafmap. Dashboard: Next.js, MapLibre, PMTiles, Tailwind, Recharts.