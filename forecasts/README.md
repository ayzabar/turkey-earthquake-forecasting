# Live forecasts

Everything else in this repository is retrospective: the models were evaluated on past
data. This folder is for forecasts issued **before** the week they forecast. The git commit
time of a forecast file is the proof that it was published in advance. Files that were
produced later are labelled retrospective in the log below.

## What is forecast

- Region: 35-43 N, 25-45 E, split into 1 x 1 degree cells; only the 136 active cells of
  `data/processed/table.parquet` are forecast (cells with at least one M >= 4 event before
  2020).
- Week: Monday 00:00 UTC (week start t) to the next Monday 00:00 UTC.
- Quantity: for every cell, the probability of **at least one M >= 4.0 earthquake** in the
  EMSC catalog during the week.
- Inputs: the same 12 features as in the evaluated models (event counts and largest
  magnitudes in the last 7/30/90/365 days, days since the last M >= 4 event, neighbouring
  cell counts, long-term rate), computed only from events before t.

## When and how it is issued

1. On Sunday (as late as possible, so that the last hours before t are covered by data) run,
   from `src/`:

       ../.venv/bin/python 21_forecast_now.py forecast --week YYYY-MM-DD

   with the date of the coming Monday. The script downloads the newest EMSC events, merges
   them with the cleaned catalog, computes the features, refits the three models with the
   hyperparameters frozen in `results/selected_params.json` on every past week whose
   outcome is already known, and writes:
   - `forecast_YYYY-MM-DD.csv`: probabilities per cell for all three models, the rank of
     each cell under the primary model, and the feature values;
   - `forecast_YYYY-MM-DD.json`: issue time, data cutoff, last event time, number of events
     and training rows, expected number of positive cells, top-10 cells, code commit;
   - `results/figures/22_forecast_YYYY-MM-DD.png`: map of the primary forecast.
2. Commit and push these files before Monday 00:00 UTC. The script refuses to run once the
   week has started.

## Primary model (declared in advance)

**Logistic regression** (C = 0.1) is the primary model. Climatology (each cell's long-term
weekly rate) is the reference; gradient boosting is reported as a secondary model. This
choice is fixed before the week starts and is not changed after seeing the outcome.

The forecast file also has `p5_*` columns: P(M >= 5), obtained from each P(M >= 4) with the
Gutenberg-Richter law (b = 1.0, the value with which all models pass the 2016-2019
count test; see `src/26_large_magnitude.py`). They are indicative only and are not
scored: in 2020-2026 the number of M >= 5 cell-weeks was 1.3-1.5 times the forecast.

## How it is scored

At least one day after the week has ended (the catalog needs time to settle), run

    ../.venv/bin/python 21_forecast_now.py evaluate --week YYYY-MM-DD

It downloads the events of the week, marks every active cell with an M >= 4.0 event as
positive, and writes:

- `evaluation_YYYY-MM-DD.csv`: per model, Brier score, Brier skill score against
  climatology (BSS > 0 means better than climatology), log-likelihood (higher is better),
  and the observed versus expected number of positive cells (expected = sum of the
  probabilities);
- `evaluation_YYYY-MM-DD_cells.csv`: the positive cells with their probability and rank
  (1 = highest of the 136 cells) under each model;
- `evaluation_YYYY-MM-DD_events.csv`: the observed M >= 4.0 events;
- `results/figures/22_evaluation_YYYY-MM-DD.png`: forecast map with the observed epicentres.

## Log of issued forecasts

| Week | Status | Note |
|---|---|---|
| 2026-12-07, 2026-12-14 | Retrospective demonstration | Generated offline to test the system |
| 2026-12-21 | **Retrospective, issued late** | The Sunday issue was missed: the file was produced on Monday 21 December at 05:27 UTC, 5.5 hours after the week started, with `--retrospective` (only events before Monday 00:00 UTC, frozen code and hyperparameters, so it is reproducible). In those 5.5 hours the EMSC catalog had 4 events in the region, none with M >= 3.5. The commit time is therefore not a proof of advance publication for this week. **Scored on 29 December:** 3 positive cells, 2.35 expected; the cells ranked 1 (east of Crete, 30%, M 5.4) and 2 (Van, 20%, M 5.3) were positive, the third (39-40 N, 26-27 E, M 4.0) was ranked 27 with 2%. BSS against climatology 0.21 (gradient boosting 0.20). The file was pushed at 05:29 UTC on 21 December and the first M >= 4 event of the week was at 12:40 UTC. |
| 2026-12-28 | **Retrospective, issued late** | The Sunday issue was missed again: the file was produced on Monday 28 December at 02:15 UTC, 2.3 hours after the week started, with `--retrospective` (only events before Monday 00:00 UTC, frozen code and hyperparameters). In those 2.3 hours the EMSC catalog already had 7 events in the region, including an M 4.3 at 00:29 UTC in the cell with the highest forecast (35-36 N, 26-27 E). The forecast does not use it, but that cell was already positive when the file was issued, so it must not be counted as a success published in advance. |

## Honest limitations

- **One or two weeks are a demonstration, not a statistical test.** In a typical week only
  about two of the 136 cells have an M >= 4 event, so the score of a single week is
  dominated by chance. These files show that the system runs live and that the forecast
  is fixed before the outcome is known. The statistical evidence for the model is the
  2020-2026 test period (`results/test_results.csv`) and the 2010-2026 walk-forward
  evaluation (`results/walk_forward_results.csv`).
- The last hours before t may have no data (issue time before Monday) or preliminary
  magnitudes; the JSON records the data cutoff and the gap. EMSC magnitudes of recent
  events can still be revised; the evaluation uses the catalog as downloaded at scoring
  time.
- Events already in `catalog_clean.parquet` keep their cleaned version; only new events are
  added from the download (`data/processed/catalog_live.parquet`).

## Files labelled retrospective

Files whose JSON says `"prospective": false` were produced with `--retrospective` after the
week had started. They use only events before t, but they were not published in advance;
the first two (2026-12-07 and 2026-12-14) exist to test the code on real data, and
2026-12-21 and 2026-12-28 were issued late (see the log).
