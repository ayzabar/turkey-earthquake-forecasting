# Probabilistic Earthquake Forecasting for Turkey

**Research question:** To what extent are earthquakes predictable? How much real forecasting
skill do machine learning models have over simple statistical baselines and over the
standard physics-based model (ETAS) on the Turkish earthquake catalog?

**Task:** Turkey is divided into 1°×1° cells. Every Monday, for every cell, each model
forecasts the probability of at least one M ≥ 4.0 earthquake in the cell within the next
7 days, using only earthquakes that happened before the forecast time.

**Answer in one line:** where an earthquake sequence will continue can be forecast; when a
new one will start cannot.

![Weekly forecasts around the 6 February 2023 Kahramanmaraş earthquakes](results/figures/16_kahramanmaras_map_sequence.png)

*Weekly forecasts of the logistic regression around the 6 February 2023 earthquakes. Before
the mainshock its cell had an ordinary 1.6%; one week later it had 85%.*

**Contents:** [Main findings](#main-findings) · [Live forecasts](#live-forecasts) ·
[Repository structure](#repository-structure) · [Setup](#setup) · [Running](#running) ·
[Data](#data) · [Evaluation design](#evaluation-design) · [Limitations](#limitations)

## Main findings

Test period 2020 – December 2026 (49,232 cell-weeks, 1.84% positive). All models were
frozen on the validation period (2016–2019) before the test period was evaluated.
95% intervals: block bootstrap over 4-week blocks, 1,000 resamples.

| Model | Brier skill score vs climatology | ROC-AUC | PR-AUC |
|---|---|---|---|
| Climatology (time-independent) | 0 (reference) | 0.749 | 0.046 |
| Logistic regression | 0.098 [0.064, 0.133] | 0.828 | 0.221 |
| Gradient boosting (LightGBM) | 0.095 | 0.828 | 0.213 |
| ETAS (physics-based) | 0.092 | 0.831 | 0.216 |
| ETAS, recalibrated on 2016–2019 | 0.098 | 0.831 | 0.216 |
| Hybrid: logistic regression features + ETAS | 0.106 | 0.831 | 0.223 |
| Neural network (MLP) on the same features | 0.080 | 0.827 | 0.221 |
| Neural network on raw 52-week sequences | 0.069 | 0.825 | 0.204 |

![Skill for all earthquakes and for mainshocks only](results/figures/14_robustness.png)

*Left: skill on all M ≥ 4 earthquakes, also with other thresholds, cell sizes and windows.
Right: the same models when only mainshocks count. The skill disappears.*

1. **There is a predictable part, and it is clustering.** Every model that uses recent
   seismicity beats climatology clearly (about 0.95 bits of information gain per event).
   The skill holds for M ≥ 3.5 and M ≥ 4.5 targets, 2° cells and a 30-day window
   (`results/figures/14_robustness.png`). With models refitted at the start of every year
   (walk-forward, 2010–2026), logistic regression, gradient boosting and ETAS beat
   climatology in all 17 years; pooled BSS 0.067 [0.047, 0.092], 0.049 without 2023.
2. **Complex models do not win.** Logistic regression is as good as gradient boosting
   (difference not significant); the best LightGBM setting uses single-split trees.
   Machine learning matches ETAS but does not beat it in a meaningful way: once ETAS is
   recalibrated the two are level, and adding ETAS to the logistic regression adds almost
   nothing (+0.001 BSS, not significant). Both capture the same information: earthquakes
   trigger earthquakes. Neural networks do worse than logistic regression: the larger
   ones memorise the training period (training BSS 0.94, validation BSS −0.51), and a
   network that learns its own features from raw weekly sequences is beaten by a linear
   model on the same inputs.
3. **Mainshocks are not predictable from the catalog.** After Gardner-Knopoff
   declustering, with only M ≥ 4 mainshocks as the target, no model is distinguishable
   from climatology (gradient boosting BSS 0.000 [−0.001, 0.001]). Features proposed as
   precursors in the literature (b-value, Benioff strain, seismic quiescence) do not help.
   On synthetic ETAS catalogs, where mainshocks are unpredictable by construction, the same
   pipeline also gives a mainshock BSS of about 0, which validates the test.
4. **Kahramanmaraş, 6 February 2023.** The forecast issued about one hour before the
   Mw 7.8 mainshock gave its cell 1.6% (climatology 1.8%, rank 33 of 136 cells); one week
   later the cell was at 85%, and M ≥ 4 events followed in 6 of the next 7 weeks. Over all
   15 M ≥ 6 mainshocks of the test period, good ranks come only from cells that were
   already active; in quiet cells the rank is close to random
   (`results/kahramanmaras_extended.csv`).
5. **The same three results hold in California** (ANSS catalog, Mc 2.4): logistic
   regression BSS 0.047, gradient boosting 0.048, ETAS 0.042 on 2020–2026; mainshocks
   |BSS| ≤ 0.003. The gain there is half as large and comes mostly from one sequence
   (2020 Monte Cristo Range M6.5).
6. **Real seismicity is more clustered than the fitted ETAS model.** In the real catalog a
   cell with an M ≥ 4 event has a 9.3 times higher chance of another one the next week;
   in catalogs simulated from the fitted ETAS parameters only about 4 times. ETAS still
   forecasts well on real data because it conditions on the observed history.
7. **Standard CSEP tests agree, and show where the forecasts are imperfect.** With the
   consistency tests used by the Collaboratory for the Study of Earthquake Predictability,
   every model beats climatology by 0.93–1.02 bits per event (T-test; same verdict as the
   block bootstrap in all 19 model pairs). ETAS and the uncalibrated models forecast too
   few events (905 observed, 655–731 expected); the models recalibrated on 2016–2019 get
   the total right. The likelihood test rejects every model, because real clustering is
   stronger than the independence these tests assume (`results/csep_results.csv`).
8. **The skill is concentrated in a few sequences, and the misses are quiet-cell
   mainshocks.** Five cells (Kahramanmaraş, Malatya, Sındırgı, Elbistan, Santorini) give
   62% of the Brier improvement. With an alarm in the top 10% of cell-weeks (threshold set
   on validation), 61% of test M ≥ 4 weeks are caught: 84% of aftershock weeks but 36% of
   mainshock weeks. 79% of the misses contain a mainshock and 76% occur in cells with no
   M ≥ 3.2 event in the previous 30 days; for such quiet-cell mainshocks the model ranks
   worse than climatology (`results/error_analysis_alarm.csv`).
9. **Unsupervised regimes do not improve the forecast.** k-means on training-period cell
   profiles finds three regimes (quiet, bursty/aftershock-dominated, deep subduction arcs;
   K chosen by silhouette). One logistic regression per regime is no better than a single
   model (test BSS 0.0974 vs 0.0979, difference [−0.002, 0.001]), and adding the regime as
   a feature is worse (`results/clustering_results.csv`).
10. **The quiet-cell weakness is real but hard to fix.** The models rank mainshocks in
    recently quiet cells below climatology already in 2010–2019, not only in the test
    period. A floor chosen on 2016–2019 (never below half the climatological probability)
    gives a small but significant test gain (BSS +0.0005 [0.0001, 0.0009]) and closes only
    a fifth of the ranking gap. This analysis is post hoc: the weakness was first seen on
    the test period (`results/quiet_floor_results.csv`).
11. **Large earthquakes: ranking yes, counts no.** Converting P(M ≥ 4) to P(M ≥ 5) and
    P(M ≥ 6) with the Gutenberg-Richter law keeps the skill for M ≥ 5 (BSS 0.013
    [0.002, 0.029], about 1 bit per event) and puts 10 of the 17 M ≥ 6 cell-weeks in the
    weekly top 10% of cells (climatology: 4). The sudden mainshocks (Kahramanmaraş,
    Samos, Düzce 2022) are missed. Every model forecasts too few large events in
    2020–2026, partly because the training-period b-value (1.30) is inflated by the old
    MD magnitudes; b = 1.0 fits the validation period
    (`results/large_magnitude_results.csv`).
12. **The results do not depend on the catalog.** The same frozen recipe on the AFAD
    catalog (Turkey's national agency, 49,970 events) gives test BSS 0.097 [0.060, 0.137]
    for logistic regression, 0.096 for gradient boosting and 0.092 for ETAS, and no skill
    for mainshocks (|BSS| <= 0.002). Forecasts trained on one catalog keep their skill when
    scored against the other catalog's earthquakes (EMSC models on AFAD labels: 0.097;
    AFAD models on EMSC labels: 0.092). Before 2010 AFAD has only about half of EMSC's
    M >= 4 events: of the EMSC M >= 4 events in 2000-2009, 31% are missing from AFAD
    (mostly Aegean and eastern border events) and 23% are below M 4 in AFAD; this weak
    early period does not change the result (`results/afad_results.csv`).

**Caveats.** About half of the test skill comes from 2023 (the Kahramanmaraş sequence);
without 2023 the logistic regression BSS is 0.063, and it is positive in every test year.
The EMSC catalog changes its dominant magnitude type from MD to ML around 2011, which
shifts small magnitudes. This explains most of the models' under-forecasting on the test
period but changes none of the conclusions above (`results/homogeneity_results.csv`).

## Live forecasts

`src/21_forecast_now.py` downloads the latest EMSC events and issues the forecast for an
upcoming week with the same features and frozen hyperparameters (tests check that its
features equal the evaluated table exactly). A forecast counts as
prospective only if it is committed to `forecasts/` before the week starts; it is scored
after the week ends. The files issued so far (weeks of 7, 14, 21 and 28 December 2026) are
retrospective and labelled as such; see the log in `forecasts/README.md`. In the
week of 21 December, 2.35 positive cells were expected and 3 observed; the two cells ranked
first and second both had an M ≥ 5 event (BSS 0.21). One or two weeks demonstrate that the
system runs live; they are not a statistical test.

## Repository structure

```
├── run.sh              runs the whole pipeline in order
├── requirements.txt    Python packages (exact versions used for the results)
├── src/                numbered pipeline scripts (01–28), shared modules, tests (test_*.py)
│   └── config.py       all constants: region, threshold, cell size, time split, seed
├── results/            result tables (CSV, JSON)
│   └── figures/        figures, numbered by topic
├── forecasts/          weekly live forecasts, their scores and the issue log
└── data/               raw and processed catalogs (created by the scripts, not in git)
```

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are needed.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Running

```bash
./run.sh
```

runs everything (about 24 minutes; the raw catalogs are downloaded on the first run).
Tests (feature leakage, metrics, split, declustering, ETAS, ETAS simulation, extra features,
live-forecast consistency, CSEP tests, magnitude scaling, AFAD cleaning and matching):
`cd src && ../.venv/bin/python -m pytest -q`

All constants (region, magnitude threshold, cell size, time split, random seed) live in
`src/config.py`.

| Script | What it does | Main output |
|---|---|---|
| `01_download_data.py` | Downloads the raw catalog from the EMSC and USGS FDSN services | `data/raw/` |
| `02_clean_eda.py` | Cleaning, map, Gutenberg-Richter plot, magnitude of completeness | `results/figures/01–04_*` |
| `03_build_table.py` | Cell × week table, features, target | `data/processed/table.parquet` |
| `04_baselines.py` | Constant-rate and climatology baselines on validation | `results/validation_baselines.csv` |
| `05_train_models.py` | Logistic regression and LightGBM, hyperparameters chosen on validation | `results/selected_params.json` |
| `06_leakage_knn.py` | KNN with a random split vs a time split | `results/leakage_knn.csv` |
| `07_final_test.py` | Final evaluation on the test period with the frozen models | `results/test_results.csv` |
| `08_case_study.py` | Forecasts around the 6 February 2023 Kahramanmaraş earthquakes | `results/figures/09_*` |
| `09_declustered.py` | Gardner-Knopoff declustering; skill on mainshocks and on quiet weeks | `results/declustered_results.csv` |
| `10_etas.py` | Space-time ETAS model: maximum-likelihood fit and weekly forecasts | `results/etas_results.csv` |
| `11_evaluation_extended.py` | Molchan diagrams, information gain, block bootstrap intervals | `results/bootstrap_ci.csv` |
| `12_extended_features.py` | b-value, Benioff strain and quiescence features; importance; entropy decision tree | `results/extended_features_results.csv` |
| `13_robustness.py` | Other thresholds, cell size and window; leakage with overlapping targets | `results/robustness_results.csv` |
| `14_hybrid.py` | ETAS recalibration and ETAS + machine learning hybrids, fitted on validation | `results/hybrid_results.csv` |
| `15_case_study_extended.py` | Weekly map sequence, all M ≥ 6 mainshocks of the test period, aftershock tracking | `results/kahramanmaras_extended.csv` |
| `16_catalog_homogeneity.py` | MD → ML magnitude change and sensitivity of the results to it | `results/homogeneity_results.csv` |
| `17_walk_forward.py` | Yearly refitting 2010–2026 (walk-forward evaluation) | `results/walk_forward_results.csv` |
| `18_neural.py` | Neural networks on features and on raw 52-week sequences | `results/neural_results.csv` |
| `19_synthetic_catalog.py` | Same pipeline on catalogs simulated from the fitted ETAS model | `results/synthetic_results.csv` |
| `20_california.py` | Same pipeline on the Californian ANSS catalog | `results/california_results.csv` |
| `21_forecast_now.py` | Live forecast for an upcoming week and its evaluation (run by hand) | `forecasts/` |
| `22_csep_tests.py` | CSEP N-, L-, S-, T- and W-tests on the test period | `results/csep_results.csv` |
| `23_error_analysis.py` | Skill map per cell; hits, misses and false alarms; rank of positive cells | `results/error_analysis_*.csv` |
| `24_cell_clustering.py` | k-means regimes of cells and per-regime models | `results/clustering_results.csv` |
| `25_quiet_cell_floor.py` | Quiet-cell weakness before 2020 and a floor fix chosen on validation | `results/quiet_floor_results.csv` |
| `26_large_magnitude.py` | P(M ≥ 5) and P(M ≥ 6) by Gutenberg-Richter scaling, b-value, evaluation | `results/large_magnitude_results.csv` |
| `27_afad_replication.py` | AFAD vs EMSC: event matching, magnitude offsets, label agreement, the same pipeline on AFAD, cross-catalog scoring | `results/afad_results.csv` |
| `28_threshold_metrics.py` | Yes/no alarms at several thresholds: confusion matrix, precision, recall, F1 | `results/threshold_metrics.csv` |

Modules: `evaluation.py` (time split, climatology, metrics), `models.py` (model
definitions), `declustering.py` (Gardner-Knopoff), `etas.py` (ETAS), `etas_simulation.py` (ETAS catalog simulation), `metrics_extra.py`
(Molchan, information gain, block bootstrap), `features_extra.py` (extra features), `csep.py`
(CSEP consistency and comparison tests), `magnitude_scaling.py` (Gutenberg-Richter scaling).

## Data

- **Source:** [EMSC](https://www.seismicportal.eu/fdsn-wsevent.html) FDSN event service
  (includes contributions from AFAD and KOERI). The USGS ComCat catalog is downloaded for
  comparison only: its completeness magnitude for Turkey is 4.2–4.7 after 2009, too high
  for an M ≥ 4 target. AFAD's public API only returns the most recent few days, so it
  cannot be used to rebuild the historical catalog from a script.
- **AFAD replication (step 27):** the AFAD catalog was downloaded from the
  [AFAD event catalog](https://deprem.afad.gov.tr/event-catalog) web interface with a small
  script that used the author's own browser session, in 54 half-year blocks (2000-01-01 to 2026-12-18 UTC, same region, M >= 3.0, all event types,
  no country filter); explosions and collapses are removed. The file is not redistributed
  here; without `data/raw/afad/afad_catalog.csv` step 27 is skipped.
- **Region:** 35–43°N, 25–45°E. **Period:** 2000 – December 2026.
- **Magnitude of completeness:** Mc = 3.2 (MAXC + 0.2, checked against b-value stability).
  Feature counts use only events with M ≥ Mc.

## Evaluation design

- **Time-based split only:** train 2005–2015, validation 2016–2019, test 2020 onwards. A row
  belongs to a period only if its whole 7-day target window lies inside the period.
  Hyperparameters are chosen on validation; the test period is used once.
- **Metrics:** Brier skill score against climatology (main metric), ROC-AUC, PR-AUC,
  reliability diagrams, Molchan diagrams, information gain per event. Accuracy is not
  used: a model that always says "no earthquake" scores about 98.5%. Precision, recall and
  F1 depend on the alarm threshold and are reported separately (step 28).
- **Uncertainty:** block bootstrap over weeks, because aftershock sequences make
  neighbouring weeks dependent.
- **Leakage:** features use only events strictly before the forecast time; unit tests check
  that an earthquake at or after the forecast time does not change that week's features.
  With overlapping 30-day targets, a random split inflates memorising models (KNN with
  k = 1: ROC-AUC 0.63 vs 0.53), which the time split avoids
  (`results/figures/14_leakage_overlap.png`).
- **Quiet weeks:** no M ≥ 4 in the cell for 30 days and no M ≥ 3.2 events in the 8
  neighbouring cells for 30 days; the BSS there is 0.005.

## Limitations

- Gardner-Knopoff windows were derived for California and do not account for rupture
  length; the Mw 7.5 Elbistan event is labelled as a separate mainshock.
- ETAS forecasts are first order (no aftershocks of aftershocks within the forecast week).
- Magnitude types (MD, ML, mb, Mw) are treated as one scale; see `16_catalog_homogeneity.py`.
- The test period is dominated by one sequence (Kahramanmaraş 2023), and there are only 15
  M ≥ 6 mainshocks in it.
- The set of active cells uses events up to 2019, so during model selection (fit on
  2005–2015) it already reflects the validation years; it never uses the test period.
- Seismic regimes are not stable: most of the Kahramanmaraş cells were quiet in 2005–2015.
- EMSC and AFAD are not independent catalogs: since 2010 most EMSC solutions for Turkey
  share AFAD's origins (30-43% of matched events have exactly the same magnitude), so the
  AFAD replication tests robustness to catalog processing, not to independent data.

## License

The code is released under the [MIT License](LICENSE). The earthquake catalogs are not
part of this repository and are not covered by it: they are downloaded from their
providers (EMSC, USGS) and remain subject to those providers' terms.
