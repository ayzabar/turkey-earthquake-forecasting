"""Step 9: Hypothesis H3 - are MAINSHOCKS predictable, or is the skill only aftershocks?

1. Declusters the catalog with Gardner-Knopoff (1974) windows (src/declustering.py),
   using events with M >= FEATURE_MC (whole catalog period, so that sequences that
   started before 2000, e.g. 1999 Izmit, are handled too).
2. New target y_main: the cell has an M >= TARGET_MAG MAINSHOCK in [t, t + 7 days).
   The features are NOT changed: they still come from the full (raw) catalog, because
   at forecast time every past earthquake is known. Only the target changes.
3. Evaluates the frozen models (results/selected_params.json, selected on the RAW
   target; no new hyperparameter search) in three scenarios:
     raw         target y (reproduces results/test_results.csv on test)
     declustered target y_main; climatology fit on y_main and used as BSS reference
     quiet       target y, only rows with days_since_m4 > 30 and nbr_n30 == 0
                 (no M >= 4 in the cell and no M >= Mc in the neighbours in the last
                 30 days); models and climatology trained on all rows with raw y
   both on validation (fit on train) and on test (fit on train + validation).

Inputs:
  data/processed/catalog_clean.parquet, data/processed/table.parquet,
  results/selected_params.json, results/test_results.csv (for the raw check)
Outputs:
  data/processed/catalog_declustered.parquet   catalog + is_mainshock (NA for M < Mc)
                                               + cluster_mainshock (event_id)
  results/declustered_results.csv
  results/figures/10_declustered_comparison.png
  results/figures/10_reliability_declustered.png
"""
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (DOWNLOAD_END, FEATURE_MC, FIGURES_DIR, HISTORY_START, HORIZON_DAYS,
                    PROCESSED_DIR, RESULTS_DIR, TARGET_MAG)
from declustering import gardner_knopoff
from evaluation import (FEATURES, evaluate, fit_climatology, plot_reliability,
                        predict_climatology, time_split)
from models import gradient_boosting, logistic_regression, predict

_spec = importlib.util.spec_from_file_location("build_table",
                                               Path(__file__).with_name("03_build_table.py"))
build_table_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_table_mod)

BUILDERS = {"Logistic regression": logistic_regression, "Gradient boosting": gradient_boosting}
EPS = 1e-9


def decluster_catalog(cat: pd.DataFrame) -> pd.DataFrame:
    cat = cat.copy()
    sub = cat[cat.mag >= FEATURE_MC - EPS]
    res = gardner_knopoff(sub)
    cat["is_mainshock"] = pd.array([pd.NA] * len(cat), dtype="boolean")
    cat.loc[sub.index, "is_mainshock"] = res.is_mainshock.to_numpy()
    cat["cluster_mainshock"] = pd.Series(pd.NA, index=cat.index, dtype=cat.event_id.dtype)
    cat.loc[sub.index, "cluster_mainshock"] = cat.event_id.loc[res.cluster_mainshock].to_numpy()
    return cat


def weekly_target(events: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """y for every table row: any event of `events` (already filtered to M >= TARGET_MAG)
    in the row's cell during [week, week + HORIZON_DAYS). Same cell assignment and day
    arithmetic as 03_build_table.build_table."""
    origin, end = pd.Timestamp(HISTORY_START), pd.Timestamp(DOWNLOAD_END)
    n_days = (end - origin).days
    ev = build_table_mod.assign_cells(events[(events.time >= origin) & (events.time < end)])
    n_lat, n_lon = build_table_mod.grid_shape()
    count = np.zeros((n_lat, n_lon, n_days), np.int32)
    day = (ev.time.dt.normalize() - origin).dt.days.to_numpy()
    np.add.at(count, (ev.i_lat.to_numpy(), ev.i_lon.to_numpy(), day), 1)
    P = build_table_mod.prefix_sum(count)
    t = (table.week - origin).dt.days.to_numpy()
    il, io = table.i_lat.to_numpy(), table.i_lon.to_numpy()
    return ((P[il, io, t + HORIZON_DAYS] - P[il, io, t]) > 0).astype(np.int8)


def fit_and_score(fit_rows, eval_rows, target, params, mask=None):
    """Fits climatology and both models on fit_rows[target], evaluates on eval_rows
    (optionally only where mask is True). Returns {model: metrics}, {model: forecast}."""
    fit = fit_rows.assign(y=fit_rows[target])
    ev = eval_rows.assign(y=eval_rows[target])
    forecasts = {"Climatology": predict_climatology(fit_climatology(fit), ev)}
    for name, builder in BUILDERS.items():
        model = builder(**params[name]).fit(fit[FEATURES], fit.y)
        forecasts[name] = predict(model, ev)
    m = np.ones(len(ev), bool) if mask is None else np.asarray(mask)
    y = ev.y.to_numpy()[m]
    p_ref = forecasts["Climatology"][m]
    out = {}
    for name, p in forecasts.items():
        r = evaluate(y, p[m], p_ref)
        out[name] = {"bss": r["bss"], "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"],
                     "event_rate": r["event_rate"], "n_rows": int(m.sum())}
    return out, {k: v[m] for k, v in forecasts.items()}, y


def describe_declustering(cat: pd.DataFrame):
    sub = cat[cat.mag >= FEATURE_MC - EPS]
    big = sub[sub.mag >= TARGET_MAG - EPS]
    print(f"Declustered {len(sub):,} events with M >= {FEATURE_MC}: "
          f"{sub.is_mainshock.sum():,} mainshocks ({sub.is_mainshock.mean():.1%})")
    print(f"  M >= {TARGET_MAG}: {big.is_mainshock.sum():,} of {len(big):,} "
          f"({big.is_mainshock.mean():.1%})")
    for start in ["2000-01-01", "2005-01-01"]:
        s, b = sub[sub.time >= start], big[big.time >= start]
        print(f"  since {start[:4]}: M>={FEATURE_MC} {s.is_mainshock.mean():.1%}, "
              f"M>={TARGET_MAG} {b.is_mainshock.mean():.1%} ({b.is_mainshock.sum()} of {len(b)})")
    kh = sub[(sub.time >= "2023-02-06") & (sub.time < "2023-02-21") & (sub.mag >= 5.5)]
    by_id = cat.set_index("event_id")
    print("Kahramanmaras sequence, M >= 5.5, 6-20 Feb 2023:")
    for _, e in kh.iterrows():
        ms = by_id.loc[e.cluster_mainshock]
        tag = "MAINSHOCK" if e.is_mainshock else f"removed by M{ms.mag:.1f} {ms.time:%Y-%m-%d %H:%M}"
        print(f"  {e.time:%Y-%m-%d %H:%M} M{e.mag:.1f} ({e.lat:.2f}, {e.lon:.2f}) -> {tag}")


def plot_comparison(results: pd.DataFrame, path, years: str):
    test = results[results.period == "test"]
    scenarios = ["raw", "declustered", "quiet"]
    labels = ["Raw target\n(all M≥4)", "Declustered target\n(M≥4 mainshocks)",
              "Quiet weeks only\n(raw target)"]
    models = ["Logistic regression", "Gradient boosting"]
    colors = ["#4C72B0", "#DD8452"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(scenarios))
    w = 0.36
    for ax, metric, title in zip(axes, ["bss", "roc_auc"],
                                 ["Brier skill score vs climatology", "ROC-AUC"]):
        for k, (model, c) in enumerate(zip(models, colors)):
            vals = [test[(test.scenario == s) & (test.model == model)][metric].iloc[0]
                    for s in scenarios]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, label=model, color=c)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        if metric == "roc_auc":
            clim = [test[(test.scenario == s) & (test.model == "Climatology")][metric].iloc[0]
                    for s in scenarios]
            ax.scatter(x, clim, marker="_", s=900, color="k", zorder=3,
                       label="Climatology")
            ax.axhline(0.5, color="grey", lw=0.8, ls=":")
            ax.set_ylim(0.4, 1.0)
        else:
            ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Test period{years}: skill with and without aftershocks", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cat = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    cat = decluster_catalog(cat)
    cat.to_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    describe_declustering(cat)

    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    target_events = cat[cat.mag >= TARGET_MAG - EPS]
    y_raw = weekly_target(target_events, table)
    assert np.array_equal(y_raw, table.y.to_numpy()), "target recomputation does not match table"
    table["y_main"] = weekly_target(target_events[target_events.is_mainshock.astype(bool)], table)
    assert (table.y_main <= table.y).all()
    print(f"\nPositive rate: y {table.y.mean():.3%}, y_main {table.y_main.mean():.3%} "
          f"(y_main/y = {table.y_main.sum() / table.y.sum():.1%} of positive rows)")

    train, valid, test = time_split(table)
    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)

    rows = []
    rel = {}
    for period, fit_rows, ev_rows in [("validation", train, valid),
                                      ("test", pd.concat([train, valid]), test)]:
        quiet = (ev_rows.days_since_m4 > 30) & (ev_rows.nbr_n30 == 0)
        for scenario, target, mask in [("raw", "y", None), ("declustered", "y_main", None),
                                       ("quiet", "y", quiet)]:
            res, fc, y = fit_and_score(fit_rows, ev_rows, target, params, mask)
            if period == "test" and scenario == "declustered":
                rel = (fc, y)
            for model, r in res.items():
                rows.append({"period": period, "scenario": scenario, "model": model, **r})
        print(f"{period}: positive rate y {ev_rows.y.mean():.3%}, y_main "
              f"{ev_rows.y_main.mean():.3%}; quiet rows {quiet.mean():.1%} of rows")
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "declustered_results.csv", index=False)
    print("\n" + results.round(4).to_string(index=False))

    # Raw test scenario must reproduce 07_final_test.py
    ref = pd.read_csv(RESULTS_DIR / "test_results.csv", index_col="model")
    raw = results[(results.period == "test") & (results.scenario == "raw")].set_index("model")
    diff = (raw[["bss", "roc_auc", "pr_auc", "event_rate"]]
            - ref.loc[raw.index, ["bss", "roc_auc", "pr_auc", "event_rate"]]).abs().max().max()
    print(f"\nRaw test vs results/test_results.csv: max abs difference {diff:.2e}")

    test_years = f" ({test.week.dt.year.min()}–{test.week.dt.year.max()})"
    plot_comparison(results, FIGURES_DIR / "10_declustered_comparison.png", test_years)
    fc, y = rel
    plot_reliability(fc, y, FIGURES_DIR / "10_reliability_declustered.png",
                     f"Reliability on test{test_years}, mainshock target")


if __name__ == "__main__":
    main()
