"""Step 13: Robustness checks and a leakage demonstration with overlapping targets.

Part 1 - Robustness: does the main result depend on the target threshold, the cell
size or the forecast window? Each variant changes ONE setting of the main set-up
(M >= 4.0, 1° cells, 7-day window) and keeps everything else:
    threshold  M >= 3.5 / 4.0 / 4.5
    cell size  1° / 2°
    window     7 days / 30 days (rows are still weekly; target is [t, t + 30 days))
The table is rebuilt with 03_build_table.build_table (loaded with importlib; its module
globals CELL_DEG, TARGET_MAG and HORIZON_DAYS are changed temporarily, the file itself
is not modified). Hyperparameters are FROZEN: LR uses C = 0.1 and GB the parameters in
results/selected_params.json (no new search; the question is "does the same recipe
work in other settings?"). For every variant, climatology, LR and GB are scored
  validation: fit on train (2005-2015), evaluate on validation (2016-2019)
  test:       fit on train + validation (2005-2019), evaluate on test (2020-)
for two targets:
  raw        any M >= threshold event in the cell during the window
  mainshock  any M >= threshold MAINSHOCK (Gardner-Knopoff, catalog_declustered.parquet)
             in the cell during the window; features unchanged (as in 09_declustered.py)
A row belongs to a period only if its whole target window lies inside the period
(split_by_horizon, the same rule as evaluation.time_split but for any window length).

Part 2 - Leakage with overlapping targets. With a 30-day window and weekly rows, the
target windows of neighbouring weeks of the same cell overlap by ~75% (23 of 30 days),
so with a random split the training set contains rows whose labels describe almost the
same earthquakes as the evaluation rows. KNN (k grid of 06_leakage_knn.py) and GB
(frozen parameters) are evaluated on 2005-2019 (test period unused) with
  random       75% / 25% of rows drawn at random (seed = config.SEED)
  time         train -> validation (window-aware boundary)
  random_valid the random-split model, scored only on its evaluation rows from
               2016-2019 (same years as the time split; removes period drift)
for the 7-day table (must reproduce results/leakage_knn.csv) and the 30-day table.

Result on this data: in every variant LR and GB beat climatology on the raw target
(test BSS 0.06-0.12) and have no skill on the mainshock target (|BSS| <= 0.01). With the
30-day window the random split clearly inflates KNN for small k (k = 1: ROC-AUC 0.63 vs
0.53; k = 10: 0.73 vs 0.65), much more than with the 7-day window (ROC gap <= 0.015);
the gap vanishes for k >= 100. GB (very smooth, frozen) is not inflated at either window.

Inputs:
  data/processed/catalog_clean.parquet, data/processed/catalog_declustered.parquet,
  data/processed/table.parquet (reproduction check), results/selected_params.json,
  results/test_results.csv, results/validation_results.csv,
  results/declustered_results.csv, results/leakage_knn.csv (reproduction checks)
Outputs:
  results/robustness_results.csv
  results/leakage_overlap.csv
  results/figures/14_robustness.png
  results/figures/14_leakage_overlap.png

Run from src/:  ../.venv/bin/python 13_robustness.py
"""
import importlib.util
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (DOWNLOAD_END, FIGURES_DIR, HISTORY_START, PROCESSED_DIR, RESULTS_DIR,
                    SEED, TEST_START, TRAIN_START, VALID_START)
from evaluation import FEATURES, evaluate, fit_climatology, predict_climatology
from models import gradient_boosting, knn, logistic_regression, predict

_spec = importlib.util.spec_from_file_location("build_table",
                                               Path(__file__).with_name("03_build_table.py"))
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)

EPS = 1e-9
LR_C = 0.1
K_GRID = [1, 3, 5, 10, 25, 50, 100, 200]
MAIN = {"cell_deg": 1.0, "target_mag": 4.0, "horizon": 7}
VARIANTS = {  # name -> settings that differ from MAIN
    "main (M≥4.0, 1°, 7 d)": {},
    "M≥3.5": {"target_mag": 3.5},
    "M≥4.5": {"target_mag": 4.5},
    "2° cells": {"cell_deg": 2.0},
    "30-day window": {"horizon": 30},
}


# ---------------------------------------------------------------- table building
def make_table(cat: pd.DataFrame, cell_deg: float, target_mag: float, horizon: int):
    """Builds the cell × week table for one setting by temporarily changing the module
    globals of 03_build_table, and adds y_main (mainshock target). Returns the table."""
    saved = (bt.CELL_DEG, bt.TARGET_MAG, bt.HORIZON_DAYS)
    bt.CELL_DEG, bt.TARGET_MAG, bt.HORIZON_DAYS = cell_deg, target_mag, horizon
    try:
        table = bt.build_table(cat[["event_id", "time", "lat", "lon", "depth", "mag",
                                    "mag_type"]])
        big = cat[cat.mag >= target_mag - EPS]
        y_raw = window_target(big, table, horizon)
        assert np.array_equal(y_raw, table.y.to_numpy()), "target recomputation mismatch"
        table["y_main"] = window_target(big[big.is_mainshock.fillna(False).astype(bool)],
                                        table, horizon)
        assert (table.y_main <= table.y).all()
    finally:
        bt.CELL_DEG, bt.TARGET_MAG, bt.HORIZON_DAYS = saved
    return table


def window_target(events: pd.DataFrame, table: pd.DataFrame, horizon: int) -> np.ndarray:
    """1 if any of `events` falls in the row's cell during [week, week + horizon).
    Same cell assignment and day arithmetic as build_table (and 09_declustered.py);
    must be called while the build_table globals are set to the variant."""
    origin, end = pd.Timestamp(HISTORY_START), pd.Timestamp(DOWNLOAD_END)
    n_days = (end - origin).days
    ev = bt.assign_cells(events[(events.time >= origin) & (events.time < end)])
    n_lat, n_lon = bt.grid_shape()
    count = np.zeros((n_lat, n_lon, n_days), np.int32)
    day = (ev.time.dt.normalize() - origin).dt.days.to_numpy()
    np.add.at(count, (ev.i_lat.to_numpy(), ev.i_lon.to_numpy(), day), 1)
    P = bt.prefix_sum(count)
    t = (table.week - origin).dt.days.to_numpy()
    il, io = table.i_lat.to_numpy(), table.i_lon.to_numpy()
    return ((P[il, io, t + horizon] - P[il, io, t]) > 0).astype(np.int8)


def split_by_horizon(table: pd.DataFrame, horizon: int):
    """Like evaluation.time_split, for any window length: a row belongs to a period
    only if its whole target window [week, week + horizon) lies inside the period."""
    end = table.week + pd.Timedelta(days=horizon)
    train = table[(table.week >= TRAIN_START) & (end <= VALID_START)]
    valid = table[(table.week >= VALID_START) & (end <= TEST_START)]
    test = table[table.week >= TEST_START]
    return train, valid, test


# ---------------------------------------------------------------- part 1
def score_models(fit_rows, eval_rows, target, gb_params):
    """Fits climatology, LR and GB on fit_rows[target]; returns {model: metrics} on
    eval_rows[target]. Climatology (fit on the same target) is the BSS reference."""
    fit = fit_rows.assign(y=fit_rows[target])
    ev = eval_rows.assign(y=eval_rows[target])
    p_clim = predict_climatology(fit_climatology(fit), ev)
    forecasts = {"Climatology": p_clim}
    for name, model in [("Logistic regression", logistic_regression(LR_C)),
                        ("Gradient boosting", gradient_boosting(**gb_params))]:
        forecasts[name] = predict(model.fit(fit[FEATURES], fit.y), ev)
    return {name: evaluate(ev.y, p, p_clim) for name, p in forecasts.items()}


def robustness(cat, gb_params):
    rows = []
    for variant, change in VARIANTS.items():
        s = {**MAIN, **change}
        t0 = time.time()
        table = make_table(cat, s["cell_deg"], s["target_mag"], s["horizon"])
        if not change:
            check_main_table(table)
        train, valid, test = split_by_horizon(table, s["horizon"])
        for period, fit_rows, ev_rows in [("validation", train, valid),
                                          ("test", pd.concat([train, valid]), test)]:
            for target, col in [("raw", "y"), ("mainshock", "y_main")]:
                for model, r in score_models(fit_rows, ev_rows, col, gb_params).items():
                    rows.append({"variant": variant, **s, "period": period, "target": target,
                                 "model": model, "bss": r["bss"], "roc_auc": r["roc_auc"],
                                 "pr_auc": r["pr_auc"], "event_rate": r["event_rate"],
                                 "n_rows": len(ev_rows), "n_fit_rows": len(fit_rows),
                                 "n_cells": table.cell.nunique()})
        res = pd.DataFrame([r for r in rows if r["variant"] == variant and r["period"] == "test"])
        bss = res.set_index(["target", "model"]).bss
        print(f"{variant:22s} cells={table.cell.nunique():3d} test pos={test.y.mean():.2%} "
              f"main={test.y_main.mean():.2%} | BSS raw LR={bss['raw', 'Logistic regression']:.3f} "
              f"GB={bss['raw', 'Gradient boosting']:.3f} | mainshock "
              f"LR={bss['mainshock', 'Logistic regression']:.4f} "
              f"GB={bss['mainshock', 'Gradient boosting']:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
    return pd.DataFrame(rows)


def check_main_table(table):
    ref = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    pd.testing.assert_frame_equal(table.drop(columns="y_main"), ref, check_dtype=False)
    print("Main variant: rebuilt table identical to data/processed/table.parquet")


def check_main_results(results):
    """Max abs difference between the main variant and the stage-1 result files."""
    main = results[results.variant == next(iter(VARIANTS))]
    cols = ["bss", "roc_auc", "pr_auc", "event_rate"]
    diffs = {}
    for name, period in [("test_results.csv", "test"), ("validation_results.csv", "validation")]:
        ref = pd.read_csv(RESULTS_DIR / name, index_col="model")
        got = main[(main.period == period) & (main.target == "raw")].set_index("model")
        diffs[name] = (got[cols] - ref.loc[got.index, cols]).abs().max().max()
    ref = pd.read_csv(RESULTS_DIR / "declustered_results.csv")
    ref = ref[ref.scenario == "declustered"].set_index(["period", "model"])
    got = main[main.target == "mainshock"].set_index(["period", "model"])
    diffs["declustered_results.csv"] = (got[cols] - ref.loc[got.index, cols]).abs().max().max()
    for k, v in diffs.items():
        print(f"Main variant vs results/{k}: max abs difference {v:.2e}")
    return diffs


def plot_robustness(results, path):
    test = results[results.period == "test"]
    variants = list(VARIANTS)
    models = [("Logistic regression", "#4C72B0"), ("Gradient boosting", "#DD8452")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    x = np.arange(len(variants))
    w = 0.36
    for ax, target, title in zip(axes, ["raw", "mainshock"],
                                 ["Raw target (all events ≥ threshold)",
                                  "Mainshock target (aftershocks removed)"]):
        for k, (model, color) in enumerate(models):
            vals = [test[(test.variant == v) & (test.target == target)
                         & (test.model == model)].bss.iloc[0] for v in variants]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, color=color, label=model)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [v.replace(" (", "\n(") for v in variants], fontsize=9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test Brier skill score vs climatology")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.suptitle("Robustness on the test period (2020–2026): frozen models, one setting "
                 "changed at a time", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- part 2
def leakage(tables, gb_params):
    """Random vs time split on 2005-2019 for KNN (k grid) and GB, for each window."""
    rows = []
    for horizon, table in tables.items():
        train, valid, _ = split_by_horizon(table, horizon)
        pool = pd.concat([train, valid])
        is_eval = np.random.default_rng(SEED).random(len(pool)) < 0.25
        in_valid_years = (pool.week >= VALID_START).to_numpy()
        splits = {"random": (pool[~is_eval], pool[is_eval]), "time": (train, valid)}
        models = [(f"KNN k={k}", k, lambda k=k: knn(k)) for k in K_GRID]
        models.append(("Gradient boosting", np.nan, lambda: gradient_boosting(**gb_params)))
        for model_name, k, build in models:
            for split, (tr, ev) in splits.items():
                model = build().fit(tr[FEATURES], tr.y)
                clim = fit_climatology(tr)
                p = predict(model, ev)
                p_clim = predict_climatology(clim, ev)
                parts = [(split, np.ones(len(ev), bool))]
                if split == "random":  # same model, only evaluation rows from 2016-2019
                    parts.append(("random_valid", in_valid_years[is_eval]))
                for name, m in parts:
                    s = evaluate(ev.y.to_numpy()[m], p[m], p_clim[m])
                    s["pr_auc_lift"] = s["pr_auc"] / s["event_rate"]
                    rows.append({"horizon": horizon, "model": model_name, "k": k,
                                 "split": name, "n_train": len(tr), "n_eval": int(m.sum()),
                                 **s})
            r = pd.DataFrame(rows[-3:]).set_index("split")
            print(f"{horizon:2d} d {model_name:18s} PR lift random={r.pr_auc_lift['random']:.2f} "
                  f"time={r.pr_auc_lift['time']:.2f} rand_valid={r.pr_auc_lift['random_valid']:.2f}"
                  f" | ROC random={r.roc_auc['random']:.3f} time={r.roc_auc['time']:.3f}"
                  f" | BSS random={r.bss['random']:.3f} time={r.bss['time']:.3f}", flush=True)
    return pd.DataFrame(rows)


def check_leakage_7d(results):
    ref = pd.read_csv(RESULTS_DIR / "leakage_knn.csv").set_index(["k", "split"])
    got = results[(results.horizon == 7) & results.model.str.startswith("KNN")
                  & results.split.isin(["random", "time"])].copy()
    got["k"] = got.k.astype(int)
    got = got.set_index(["k", "split"])
    cols = ["brier", "bss", "roc_auc", "pr_auc", "event_rate", "pr_auc_lift"]
    diff = (got[cols] - ref.loc[got.index, cols]).abs().max().max()
    print(f"7-day KNN vs results/leakage_knn.csv: max abs difference {diff:.2e}")
    return diff


def plot_leakage(results, path):
    knn_res = results[results.model.str.startswith("KNN")]
    gb = results[results.model == "Gradient boosting"]
    metrics = [("bss", "Brier skill score"), ("roc_auc", "ROC-AUC"),
               ("pr_auc_lift", "PR-AUC / event rate")]
    colors = {"random": "#c0392b", "time": "#1f5fa8"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (metric, label) in zip(axes[0], metrics):
        for horizon, ls, marker in [(7, "--", "s"), (30, "-", "o")]:
            for split in ["random", "time"]:
                r = knn_res[(knn_res.horizon == horizon) & (knn_res.split == split)]
                ax.plot(r.k, r[metric], ls, marker=marker, color=colors[split],
                        label=f"{horizon}-day, {split} split", alpha=0.9)
        ax.set_xscale("log")
        ax.set_xlabel("k (number of neighbours)")
        ax.set_title(f"KNN: {label}")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylim(-0.45, 0.06)
    axes[0, 0].set_title("KNN: Brier skill score (k = 1 below the axis)")
    axes[0, 0].axhline(0, color="k", lw=0.8)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    x = np.arange(2)
    w = 0.36
    for ax, (metric, label) in zip(axes[1], metrics):
        for j, split in enumerate(["random", "time"]):
            vals = [gb[(gb.horizon == h) & (gb.split == split)][metric].iloc[0] for h in (7, 30)]
            bars = ax.bar(x + (j - 0.5) * w, vals, w, color=colors[split],
                          label=f"{split} split")
            ax.bar_label(bars, fmt="%.3f" if metric != "pr_auc_lift" else "%.2f",
                         fontsize=8, padding=2)
        ax.set_xticks(x, ["7-day window", "30-day window"])
        ax.set_title(f"Gradient boosting: {label}")
        ax.grid(axis="y", alpha=0.3)
        if metric == "roc_auc":
            ax.set_ylim(0.5, 1.0)
        if metric == "bss":
            ax.axhline(0, color="k", lw=0.8)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle("Random vs time split on 2005–2019: target windows of neighbouring weeks "
                 "overlap with a 30-day window, not with a 7-day window", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    cat = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    clean = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    assert np.array_equal(cat.event_id.to_numpy(), clean.event_id.to_numpy())
    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)
    assert params["Logistic regression"]["C"] == LR_C
    gb_params = params["Gradient boosting"]

    print("=== Part 1: robustness ===")
    results = robustness(cat, gb_params)
    results.to_csv(RESULTS_DIR / "robustness_results.csv", index=False)
    check_main_results(results)
    plot_robustness(results, FIGURES_DIR / "14_robustness.png")

    print("\n=== Part 2: leakage with overlapping targets ===")
    tables = {h: make_table(cat, MAIN["cell_deg"], MAIN["target_mag"], h) for h in (7, 30)}
    leak = leakage(tables, gb_params)
    leak.to_csv(RESULTS_DIR / "leakage_overlap.csv", index=False)
    check_leakage_7d(leak)
    plot_leakage(leak, FIGURES_DIR / "14_leakage_overlap.png")
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
