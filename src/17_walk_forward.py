"""Step 17: Walk-forward (expanding window) evaluation, 2010-2026.

Purpose:
  The main set-up has ONE test period (2020+), whose result depends a lot on 2023
  (Kahramanmaras). Here every model is refit at the start of each year Y with all the
  data known at that moment and then forecasts year Y, like an operational forecaster
  that is updated once a year. The evaluation then covers 17 years (2010-2026).

For every year Y = 2010, 2011, ..., 2026:
  fit rows      every table row with week >= TRAIN_START (2005) whose target window
                [week, week + 7 days) ends on or before 1 January Y (expanding window)
  forecast rows every table row whose week starts in year Y
  models        climatology (evaluation.fit_climatology), logistic regression (C = 0.1,
                models.logistic_regression), gradient boosting (results/selected_params.json)
                -> all refit every year, hyperparameters frozen (no new search);
                ETAS (src/etas.py) refit every year on the catalog known at 1 January Y
                (target events 2005-01-01 .. Y-01-01; run_fit / forecast of 10_etas.py:
                background map from Gardner-Knopoff run on the catalog cut at Y-01-01,
                b-value from the fit period)
  targets       raw: y = any M >= 4 in the cell-week;
                mainshock: y_main = any M >= 4 Gardner-Knopoff mainshock (as in
                09_declustered.py). Climatology, LR and GB are refit on y_main and the
                mainshock climatology is the BSS reference; ETAS keeps its (all-event)
                forecast, as in 10_etas.py.

Note on the mainshock target: the Gardner-Knopoff labels (catalog_declustered.parquet) are
computed once from the whole catalog. Whether an event is an aftershock is decided by
earlier, larger events, so that part is known at forecast time; but an event close to a
year boundary can be turned from "mainshock" into a foreshock by a LARGER event that only
happens after the boundary (it then becomes an aftershock of nothing and joins that later
cluster). This is a small amount of future information in the TARGET labels of the
training rows near the end of a fit period. The features never use the labels (they come
from the raw catalog), so there is no leakage into the features.

Reproduction check (printed and asserted): for Y = 2020 the fit rows are the main set-up's
train + validation rows plus the one week 2015-12-28 that straddles 1 January 2016 (it is
left out of both train and validation by evaluation.time_split, but here its target window
ends before 2020). This is asserted; then the walk-forward model code, fitted on the
train + validation rows in 07's row order, must reproduce the 2020 test forecasts of
07_final_test.py exactly (climatology, LR, GB). ETAS for Y = 2020 uses the same fit
window as the "train_valid" fit of 10_etas.py and must reproduce its 2020 forecasts.
The (small) difference of the real walk-forward forecasts, caused by the extra week and
by the row order (gradient boosting subsamples rows), is printed as well.

Evaluation:
  results/walk_forward_yearly.csv   per year x target x model: BSS (reference = that
                                    year's walk-forward climatology of the same target),
                                    ROC-AUC, PR-AUC, number of events, mean forecast /
                                    observed event rate
  results/walk_forward_results.csv  pooled over the years of a subset (all 2010-2026,
                                    without 2023, 2010-2019, 2020-2026): BSS, ROC-AUC,
                                    PR-AUC with block bootstrap 95 % intervals (4-week
                                    blocks, 1000 replicates, metrics_extra.block_bootstrap)
                                    and the paired differences LR - GB, LR - ETAS, GB - ETAS
                                    (and every model - climatology). Pooled BSS =
                                    1 - sum BS_model / sum BS_climatology over all rows.

Inputs:
  data/processed/table.parquet, data/processed/catalog_clean.parquet,
  data/processed/catalog_declustered.parquet, results/selected_params.json,
  data/processed/test_predictions.parquet, data/processed/pred_etas.parquet (checks)
Outputs:
  data/processed/pred_walk_forward.parquet  (deliberately WITHOUT a "period" column)
  results/walk_forward_yearly.csv, results/walk_forward_results.csv
  results/figures/18_walk_forward_bss_by_year.png, results/figures/18_walk_forward_pooled.png

Run from src/:  ../.venv/bin/python 17_walk_forward.py
                ../.venv/bin/python 17_walk_forward.py --reuse   (only re-evaluate and
                re-plot from an existing pred_walk_forward.parquet, no refitting)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (FEATURE_MC, FIGURES_DIR, HISTORY_START, HORIZON_DAYS, PROCESSED_DIR,
                    REGION, RESULTS_DIR, TARGET_MAG, TRAIN_START)
from evaluation import FEATURES, evaluate, fit_climatology, predict_climatology, time_split
from metrics_extra import block_bootstrap, extended_metrics, model_pairs, summarise_bootstrap
from models import gradient_boosting, logistic_regression, predict


def _load(module_name, file_name):
    spec = importlib.util.spec_from_file_location(module_name,
                                                  Path(__file__).with_name(file_name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


declustered_mod = _load("declustered", "09_declustered.py")
etas_mod = _load("etas_benchmark", "10_etas.py")

YEARS = list(range(2010, 2027))
ETAS_REFIT_EVERY = 1          # years between ETAS refits (2 if the fits take too long)
EPS = 1e-9
N_BOOT, BLOCK_WEEKS = 1000, 4

MODELS = ["Climatology", "Logistic regression", "Gradient boosting", "ETAS"]
REF = "Climatology"
# prediction column for every (target, model)
COLUMNS = {
    "raw": {"Climatology": "p_climatology_wf", "Logistic regression": "p_lr_wf",
            "Gradient boosting": "p_gb_wf", "ETAS": "p_etas_wf"},
    "mainshock": {"Climatology": "p_climatology_main_wf", "Logistic regression": "p_lr_main_wf",
                  "Gradient boosting": "p_gb_main_wf", "ETAS": "p_etas_wf"},
}
TARGET_COL = {"raw": "y", "mainshock": "y_main"}
SUBSETS = {"2010-2026": lambda yr: yr >= 2010,
           "2010-2026 without 2023": lambda yr: (yr >= 2010) & (yr != 2023),
           "2010-2019": lambda yr: (yr >= 2010) & (yr <= 2019),
           "2020-2026": lambda yr: yr >= 2020}
COLORS = {"Climatology": "grey", "Logistic regression": "#4C72B0",
          "Gradient boosting": "#DD8452", "ETAS": "#C44E52"}
SHORT = {"Logistic regression": "LR", "Gradient boosting": "GB", "ETAS": "ETAS",
         "Climatology": "Climatology"}


# --------------------------------------------------------------------------- data
def load_table() -> pd.DataFrame:
    """Feature table + mainshock target y_main (exactly as in 09_declustered / 10_etas)."""
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    dec = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    big = dec[dec.mag >= TARGET_MAG - EPS]
    table["y_main"] = declustered_mod.weekly_target(big[big.is_mainshock.astype(bool)], table)
    table["year"] = table.week.dt.year
    return table


def fit_rows(table: pd.DataFrame, year: int) -> pd.DataFrame:
    """Expanding window: target window ends on or before 1 January `year`."""
    end = table.week + pd.Timedelta(days=HORIZON_DAYS)
    return table[(table.week >= TRAIN_START) & (end <= pd.Timestamp(f"{year}-01-01"))]


def ml_forecasts(fit: pd.DataFrame, ev: pd.DataFrame, target: str, params: dict) -> dict:
    """Climatology, LR and GB fitted on fit[target], forecasts for ev."""
    fit = fit.assign(y=fit[target])
    out = {"Climatology": predict_climatology(fit_climatology(fit), ev)}
    lr = logistic_regression(**params["Logistic regression"]).fit(fit[FEATURES], fit.y)
    gb = gradient_boosting(**params["Gradient boosting"]).fit(fit[FEATURES], fit.y)
    out["Logistic regression"] = predict(lr, ev)
    out["Gradient boosting"] = predict(gb, ev)
    return out


def load_catalog():
    """Catalog for ETAS, as in 10_etas.main: cat_mc (M >= Mc, 1998+, for Gardner-Knopoff)
    and cat (M >= Mc from HISTORY_START, the ETAS events)."""
    raw = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    cat_mc = raw[raw.mag >= FEATURE_MC - EPS].reset_index(drop=True)
    cat = cat_mc[cat_mc.time >= HISTORY_START].reset_index(drop=True)
    inside = (cat.lat.between(REGION["lat_min"], REGION["lat_max"])
              & cat.lon.between(REGION["lon_min"], REGION["lon_max"]))
    assert inside.all()
    return cat_mc, cat


# --------------------------------------------------------------------------- check
def check_2020(table: pd.DataFrame, params: dict, wf_2020: pd.DataFrame):
    """Y = 2020 against the main set-up (07_final_test.py, 10_etas.py)."""
    print("\n=== Reproduction check, Y = 2020 ===")
    train, valid, _ = time_split(table)
    main_fit = pd.concat([train, valid])
    wf_fit = fit_rows(table, 2020)
    extra = wf_fit.loc[wf_fit.index.difference(main_fit.index)]
    assert main_fit.index.isin(wf_fit.index).all(), "main fit rows missing from walk-forward"
    extra_weeks = sorted(extra.week.dt.date.unique())
    print(f"Fit rows: main set-up {len(main_fit):,}, walk-forward {len(wf_fit):,}; "
          f"extra rows {len(extra)} = week(s) {extra_weeks} (straddles 2016-01-01, "
          f"excluded by time_split)")
    assert extra_weeks == [pd.Timestamp("2015-12-28").date()]

    ref = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    ref = ref[ref.week.dt.year == 2020].sort_values(["week", "cell"]).reset_index(drop=True)
    ev = table[table.year == 2020].sort_values(["week", "cell"]).reset_index(drop=True)
    assert (ev[["week", "cell"]].values == ref[["week", "cell"]].values).all()
    same_fit = wf_fit.loc[wf_fit.index.isin(main_fit.index)]
    assert same_fit.sort_index().equals(main_fit.sort_index())
    print("  walk-forward fit rows without the extra week == train + valid (same rows)")
    # Same rows in the same order as 07 (train rows, then validation rows): gradient
    # boosting draws row subsamples, so its result depends on the row order.
    fc = ml_forecasts(main_fit, ev, "y", params)
    pairs = [("Climatology", "p_climatology"), ("Logistic regression", "p_logistic_regression"),
             ("Gradient boosting", "p_gradient_boosting")]
    for model, col in pairs:
        d = np.abs(fc[model] - ref[col].to_numpy()).max()
        print(f"  {model:20s} walk-forward code, 07 fit rows: max |p - p_07| = {d:.2e}")
        assert d < 1e-12, f"{model}: walk-forward 2020 does not reproduce 07_final_test"
    wf = wf_2020.sort_values(["week", "cell"]).reset_index(drop=True)
    for model, col in pairs:
        c = COLUMNS["raw"][model]
        d = np.abs(wf[c].to_numpy() - ref[col].to_numpy())
        print(f"  {model:20s} real walk-forward (extra week, table row order): max |diff| = "
              f"{d.max():.2e}, mean |diff| = {d.mean():.2e}")
    et = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet")
    et = et[(et.period == "test") & (et.week.dt.year == 2020)].sort_values(["week", "cell"])
    d = np.abs(wf.p_etas_wf.to_numpy() - et.p_etas.to_numpy()).max()
    print(f"  {'ETAS':20s} same fit window as 10_etas 'train_valid': max |diff| = {d:.2e}")
    assert d < 1e-12, "ETAS: walk-forward 2020 does not reproduce 10_etas"
    return d


# --------------------------------------------------------------------------- walk-forward
def run_walk_forward(table: pd.DataFrame, params: dict) -> pd.DataFrame:
    cat_mc, cat = load_catalog()
    preds = []
    etas_state, etas_seconds = None, 0.0
    for year in YEARS:
        fit = fit_rows(table, year)
        ev = table[table.year == year].sort_values(["week", "cell"]).reset_index(drop=True)
        t0 = time.time()
        out = ev[["week", "cell", "year", "i_lat", "i_lon", "y", "y_main"]].copy()
        for target in ["raw", "mainshock"]:
            fc = ml_forecasts(fit, ev, TARGET_COL[target], params)
            for model, p in fc.items():
                out[COLUMNS[target][model]] = p
        t_ml = time.time() - t0

        if etas_state is None or (year - etas_state["year"]) >= ETAS_REFIT_EVERY:
            t0 = time.time()
            summary, par, b, bg = etas_mod.run_fit(f"WF {year}", TRAIN_START, f"{year}-01-01",
                                                   cat_mc, cat)
            etas_state = {"year": year, "par": par, "b": b, "bg": bg, "summary": summary}
            etas_seconds += time.time() - t0
        _, p, p_bg = etas_mod.forecast(ev, etas_state["par"], etas_state["b"],
                                       etas_state["bg"], cat)
        out["p_etas_wf"] = p
        out["p_etas_background_wf"] = p_bg
        out["etas_fit_year"] = etas_state["year"]
        out["etas_branching_ratio"] = etas_state["summary"]["branching_ratio"]
        preds.append(out)
        print(f"Year {year}: fit rows {len(fit):,}, forecast rows {len(ev):,}, "
              f"events y={int(ev.y.sum())} y_main={int(ev.y_main.sum())}, ML {t_ml:.0f} s, "
              f"ETAS total so far {etas_seconds / 60:.1f} min", flush=True)
    print(f"\nETAS fitting time: {etas_seconds / 60:.1f} min "
          f"(refit every {ETAS_REFIT_EVERY} year(s))")
    return pd.concat(preds, ignore_index=True)


# --------------------------------------------------------------------------- evaluation
def yearly_results(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (year, target), g in [((y, t), pred[pred.year == y]) for y in YEARS
                              for t in ["raw", "mainshock"]]:
        y = g[TARGET_COL[target]].to_numpy()
        p_ref = g[COLUMNS[target][REF]].to_numpy()
        for model in MODELS:
            p = g[COLUMNS[target][model]].to_numpy()
            r = evaluate(y, p, p_ref) if y.sum() > 0 else {}
            rows.append({"year": year, "target": target, "model": model,
                         "bss": r.get("bss", np.nan), "roc_auc": r.get("roc_auc", np.nan),
                         "pr_auc": r.get("pr_auc", np.nan), "n_events": int(y.sum()),
                         "n_rows": len(y), "mean_forecast": float(p.mean()),
                         "event_rate": float(y.mean()),
                         "calib_ratio": float(p.mean() / y.mean()) if y.sum() else np.nan})
    return pd.DataFrame(rows)


def pooled_results(pred: pd.DataFrame) -> pd.DataFrame:
    out = []
    for subset, sel in SUBSETS.items():
        g = pred[sel(pred.year)]
        for target in ["raw", "mainshock"]:
            y = g[TARGET_COL[target]].to_numpy()
            fc = {m: g[COLUMNS[target][m]].to_numpy() for m in MODELS}
            point = {m: extended_metrics(y, p, fc[REF]) for m, p in fc.items()}
            boot = block_bootstrap(y, fc, REF, g.week, block_weeks=BLOCK_WEEKS, n_boot=N_BOOT)
            s = summarise_bootstrap(boot, point, model_pairs(MODELS, REF),
                                    metrics=["bss", "roc_auc", "pr_auc"])
            s.insert(0, "target", target)
            s.insert(0, "subset", subset)
            s["calib_ratio"] = [point[n]["mean_forecast"] / point[n]["event_rate"]
                                if k == "model" else np.nan for k, n in zip(s.kind, s.name)]
            s["n_rows"], s["n_events"] = len(y), int(y.sum())
            out.append(s)
            print(f"  bootstrap done: {subset}, {target}", flush=True)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- figures
def plot_by_year(yearly: pd.DataFrame, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    titles = {"raw": "Raw target: any M≥4 in the cell-week",
              "mainshock": "Mainshock target: M≥4 Gardner-Knopoff mainshock in the cell-week"}
    for ax, target in zip(axes, ["raw", "mainshock"]):
        d = yearly[yearly.target == target]
        ax.axhline(0, color=COLORS["Climatology"], lw=1.5, ls="--",
                   label="Climatology (reference, BSS = 0)")
        for model in MODELS[1:]:
            m = d[d.model == model]
            ax.plot(m.year, m.bss, "o-", color=COLORS[model], label=model, lw=1.8, ms=5)
        ax.axvspan(2010.5, 2012.5, color="#EEE8D5", zorder=0)
        ax.axvline(2020, color="k", lw=0.8, ls=":")
        lo = max(d.bss.min(), -0.6)
        hi = d.bss.max()
        ax.set_ylim(lo - 0.05, hi + 0.08)
        ax.text(2011.5, hi + 0.04, "magnitude-type\nchange (MD→ML)", ha="center", va="top",
                fontsize=8)
        ax.text(2020.1, hi + 0.04, "main-set-up test period →", fontsize=8, va="top")
        clipped = d[d.bss < lo - 0.05]
        for _, r in clipped.iterrows():
            ax.annotate(f"{r.bss:.2f}", (r.year, lo - 0.04), color=COLORS[r.model],
                        fontsize=7, ha="center")
        ax.set_ylabel("Brier skill score vs climatology")
        ax.set_title(titles[target])
        ax.grid(alpha=0.3)
        ev = d[d.model == REF].set_index("year").n_events
        ax2 = ax.twinx()
        ax2.bar(ev.index, ev.values, width=0.6, color="grey", alpha=0.15)
        ax2.set_ylabel("Positive cell-weeks in the year", color="grey")
        ax2.tick_params(axis="y", colors="grey")
        ax2.set_ylim(0, ev.max() * 3)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.legend(loc="lower left", fontsize=8, ncol=2)
    axes[1].set_xticks(YEARS)
    axes[1].set_xlabel("Forecast year (models refit on all data before 1 January)")
    fig.suptitle("Walk-forward evaluation: yearly skill, 2010–2026", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pooled(pooled: pd.DataFrame, path):
    d = pooled[(pooled.kind == "model") & (pooled.metric == "bss") & (pooled.name != REF)]
    subsets = list(SUBSETS)
    models = MODELS[1:]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(subsets))
    w = 0.26
    for ax, target, title in zip(axes, ["raw", "mainshock"],
                                 ["Raw target (any M≥4)", "Mainshock target (M≥4 mainshocks)"]):
        t = d[d.target == target]
        for k, model in enumerate(models):
            m = t[t.name == model].set_index("subset").loc[subsets]
            err = np.vstack([m.estimate - m.ci_low, m.ci_high - m.estimate])
            bars = ax.bar(x + (k - 1) * w, m.estimate, w, yerr=err, capsize=3,
                          color=COLORS[model], label=model, error_kw={"lw": 1})
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in m.estimate], fontsize=7,
                         padding=3, label_type="edge", rotation=90)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [s.replace(" without", "\nwithout") for s in subsets], fontsize=9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel("Pooled BSS vs walk-forward climatology")
        lo, hi = min(0, t.ci_low.min()), max(0, t.ci_high.max())
        ax.set_ylim(lo - 0.25 * (hi - lo) - 0.01, hi + 0.25 * (hi - lo) + 0.01)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Walk-forward, pooled over the years (95 % block bootstrap intervals, "
                 f"{BLOCK_WEEKS}-week blocks, {N_BOOT} replicates)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    reuse = "--reuse" in sys.argv
    table = load_table()
    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)
    path = PROCESSED_DIR / "pred_walk_forward.parquet"
    if reuse:
        pred = pd.read_parquet(path)
    else:
        pred = run_walk_forward(table, params)
        assert "period" not in pred.columns
        pred.to_parquet(path)
    check_2020(table, params, pred[pred.year == 2020])

    yearly = yearly_results(pred)
    yearly.to_csv(RESULTS_DIR / "walk_forward_yearly.csv", index=False)
    print("\nYearly BSS (rows: year; columns: target / model)")
    print(yearly.pivot_table(index="year", columns=["target", "model"], values="bss")
          .rename(columns=SHORT).round(3).to_string())
    print("\nYearly calibration ratio (mean forecast / observed), raw target")
    print(yearly[yearly.target == "raw"].pivot(index="year", columns="model",
                                               values="calib_ratio").round(2).to_string())
    for target in ["raw", "mainshock"]:
        b = yearly[yearly.target == target].pivot(index="year", columns="model", values="bss")
        print(f"\n{target}: years with BSS > 0 (better than climatology): "
              + ", ".join(f"{SHORT[m]} {int((b[m] > 0).sum())}/{len(b)}" for m in MODELS[1:]))
        for m in MODELS[1:3]:
            print(f"  {SHORT[m]} better than ETAS in {int((b[m] > b['ETAS']).sum())}/{len(b)} "
                  f"years; better than the other ML model in "
                  f"{int((b[m] > b[[x for x in MODELS[1:3] if x != m][0]]).sum())}/{len(b)}")

    print("\nBlock bootstrap (this takes a few minutes)")
    pooled = pooled_results(pred)
    pooled.to_csv(RESULTS_DIR / "walk_forward_results.csv", index=False)
    show = pooled[pooled.metric == "bss"][["subset", "target", "kind", "name", "estimate",
                                           "ci_low", "ci_high", "p_le0"]]
    print("\nPooled BSS with 95 % intervals\n" + show.round(4).to_string(index=False))
    auc = pooled[(pooled.kind == "model") & (pooled.metric != "bss")]
    print("\nPooled ROC-AUC / PR-AUC\n" + auc.pivot_table(
        index=["subset", "target", "name"], columns="metric", values="estimate")
        .round(4).to_string())

    plot_by_year(yearly, FIGURES_DIR / "18_walk_forward_bss_by_year.png")
    plot_pooled(pooled, FIGURES_DIR / "18_walk_forward_pooled.png")


if __name__ == "__main__":
    main()
