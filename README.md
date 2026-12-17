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
| `05_train_models.py` | Logistic regression and LightGBM, hyperparameters chosen on validation | `results/validation_results.csv`, `results/selected_params.json` |
| `06_leakage_knn.py` | KNN with a random split vs a time split | `results/leakage_knn.csv` |
| `07_final_test.py` | Final evaluation on the test period with the frozen models (run once) | `results/test_results.csv` |
| `08_case_study.py` | Forecasts around the 6 February 2023 Kahramanmaraş earthquakes | `results/figures/09_*`, `results/kahramanmaras_weeks.csv` |
| `09_declustered.py` | Gardner-Knopoff declustering; skill on mainshocks only and on quiet weeks | `results/declustered_results.csv` |

`evaluation.py` holds the time split, the climatology reference and all metrics; `models.py`
holds the model definitions; `declustering.py` the Gardner-Knopoff window method.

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

## Results (stage 1)

Test period 2020 – December 2026 (49,232 cell-weeks, 1.84% positive). Models were frozen
on the validation period (2016–2019) before the test set was evaluated.

| Model | Brier skill score | ROC-AUC | PR-AUC |
|---|---|---|---|
| Climatology | 0 (reference) | 0.749 | 0.046 |
| Logistic regression | 0.098 | 0.828 | 0.221 |
| Gradient boosting (LightGBM) | 0.095 | 0.828 | 0.213 |

- Models using recent seismicity clearly beat the time-independent climatology,
  mainly because earthquakes cluster in time (aftershocks).
- Logistic regression is as good as gradient boosting. On validation the best LightGBM
  setting uses single-split trees (an additive model without feature interactions).
- **Without aftershocks the skill disappears.** After Gardner-Knopoff declustering, with the
  target restricted to M ≥ 4 mainshocks, the test BSS is −0.002 (logistic regression) and
  0.000 (gradient boosting). On quiet cell-weeks (no M ≥ 4 in the cell for 30 days and no
  M ≥ 3.2 events in the 8 neighbouring cells for 30 days) the BSS is 0.005.
- **Kahramanmaraş, 6 February 2023:** the forecast issued about one hour before the Mw 7.8
  mainshock gave its cell 1.6% (climatology 1.8%, rank 33 of 136 cells). One week later the
  same cell was forecast at 85%, and M ≥ 4 events followed in 6 of the next 7 weeks.
- Leakage experiment: a random split inflates the PR-AUC of KNN with small k by up to
  ~50%, but makes little difference for large k (`results/figures/07_leakage_knn.png`).
