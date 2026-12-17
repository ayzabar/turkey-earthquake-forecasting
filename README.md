# Probabilistic Earthquake Forecasting for Turkey

**Research question:** To what extent are earthquakes predictable? How much real forecasting
skill do machine learning models have over simple statistical baselines on the Turkish
earthquake catalog?

**Task:** Turkey is divided into 1°×1° cells. For every cell and every week, the model
forecasts the probability of at least one M ≥ 4.0 earthquake in the cell within the next 7 days.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Running

```bash
./run.sh
```

or step by step (from `src/`):

| Script | What it does | Output |
|---|---|---|
| `01_download_data.py` | Downloads the raw catalog from the USGS and EMSC FDSN services | `data/raw/` |
| `02_clean_eda.py` | Cleaning, map, Gutenberg-Richter plot, magnitude of completeness (Mc) | `data/processed/catalog_clean.parquet`, `results/` |
| `03_build_table.py` | Cell × week table, features, target | `data/processed/table.parquet` |
| `04_baselines.py` | Constant-rate and climatology baselines on the validation period | `results/validation_baselines.csv` |

`evaluation.py` holds the time split, the climatology reference and all metrics.

All constants (region, magnitude threshold, cell size, time split, random seed) live in
`src/config.py`.

Tests (feature leakage, metrics, split): `cd src && ../.venv/bin/python -m pytest -q`

## Data

- **Source:** [EMSC](https://www.seismicportal.eu/fdsn-wsevent.html) FDSN event service
  (includes contributions from AFAD and KOERI). The USGS ComCat catalog is downloaded for
  comparison only: its completeness magnitude for Turkey is 4.2–4.7 after 2009, which is
  too high for an M ≥ 4 target.
- AFAD's public API only returns the most recent few days, so it cannot be used to rebuild
  the historical catalog from a script.
- **Region:** 35–43°N, 25–45°E. **Period:** 2000 – December 2026.
- **Magnitude of completeness:** Mc = 3.2 (MAXC + 0.2, checked against b-value stability;
  b = 1.10 above Mc). Feature counts use only events with M ≥ Mc.

## Evaluation design

- Time-based split only: train 2005–2015, validation 2016–2019, test 2020 onwards.
- Metrics: Brier skill score against climatology, ROC-AUC, PR-AUC, reliability diagram.
  Accuracy is not reported (a model that always says "no earthquake" scores ~98.5%).
