#!/usr/bin/env bash
# Runs the whole pipeline (about 24 minutes). Skips the download if the raw data already exists.
set -euo pipefail
cd "$(dirname "$0")/src"
PY=../.venv/bin/python

if [[ ! -f ../data/raw/catalog_emsc.csv || ! -f ../data/raw/catalog_usgs.csv ]]; then
  $PY 01_download_data.py
fi
# Stage 1: data, baselines, machine learning, case study, declustering
$PY 02_clean_eda.py
$PY 03_build_table.py
$PY 04_baselines.py
$PY 05_train_models.py
$PY 06_leakage_knn.py
$PY 07_final_test.py
$PY 08_case_study.py
$PY 09_declustered.py
# Stage 2: ETAS, extended evaluation, extra features, robustness, hybrid, catalog homogeneity
$PY 10_etas.py
$PY 11_evaluation_extended.py      # writes pred_baselines.parquet, used by 14 and 15
$PY 12_extended_features.py
$PY 13_robustness.py
$PY 14_hybrid.py
$PY 15_case_study_extended.py
$PY 16_catalog_homogeneity.py
# Stage 3: walk-forward evaluation, neural networks, synthetic catalogs, California
$PY 17_walk_forward.py
$PY 18_neural.py
$PY 19_synthetic_catalog.py
$PY 20_california.py               # ETAS rows are reused; add --etas to refit (~15 min, ~9 GB RAM)
# Stage 4: CSEP tests, error analysis, cell clustering, quiet-cell floor, large magnitudes
# (21_forecast_now.py issues live forecasts and is run by hand; see forecasts/README.md)
$PY 22_csep_tests.py
$PY 23_error_analysis.py
$PY 24_cell_clustering.py
$PY 25_quiet_cell_floor.py
$PY 26_large_magnitude.py
$PY 11_evaluation_extended.py      # again, so that the hybrid, neural, clustering and floor forecasts are included
$PY 28_threshold_metrics.py       # precision, recall and F1 at several alarm thresholds
# Stage 5: replication with the AFAD catalog (skipped if data/raw/afad/afad_catalog.csv is missing)
$PY 27_afad_replication.py --etas  # ~2 min
$PY -m pytest -q
