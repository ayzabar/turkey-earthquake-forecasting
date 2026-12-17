#!/usr/bin/env bash
# Runs the whole pipeline. Skips the download if the raw data already exists.
set -euo pipefail
cd "$(dirname "$0")/src"
PY=../.venv/bin/python

if [[ ! -f ../data/raw/catalog_emsc.csv || ! -f ../data/raw/catalog_usgs.csv ]]; then
  $PY 01_download_data.py
fi
$PY 02_clean_eda.py
$PY 03_build_table.py
$PY 04_baselines.py
$PY 05_train_models.py
$PY 06_leakage_knn.py
$PY 07_final_test.py
$PY 08_case_study.py
$PY 09_declustered.py
$PY -m pytest test_leakage.py test_metrics.py test_declustering.py -q
