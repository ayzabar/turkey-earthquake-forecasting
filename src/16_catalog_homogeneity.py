"""Step 16: Catalog homogeneity - the EMSC magnitude-type change around 2011.

Finding: in the EMSC catalog (Turkey, M >= 3.2) the dominant magnitude type is MD
(duration magnitude) up to 2010 and ML (local magnitude) from 2011 on. At the same
time the share of M >= 4 events among M >= 3.2 events roughly doubles: the yearly
number of M >= 4 events stays similar while the number of M >= 3.2 events halves.
The small magnitudes seem to have shifted with the scale change. This affects Mc,
the b-value, the count features (n7 ... n365 count M >= FEATURE_MC events) and the
training data: the models are trained on 2005-2019 (mostly the MD era) and tested
on 2020+ (ML era).

Part 1 - Documentation
  * yearly table: counts, M >= 4 share, magnitude-type shares (M >= 3.2), yearly
    MAXC Mc and Aki b-value (Mc = 3.2), with the functions of 02_clean_eda.py
  * Gutenberg-Richter (cumulative, per year) for the MD era (2005-2010) and the ML era
    (2013-2019; 2011-2012 are left out as transition years with the 2011 Van sequence)
  * a simple DIAGNOSTIC scale offset Delta: "ML-era magnitude ~ MD magnitude + Delta".
    Only events with mag_type MD are shifted (in the MD era the M >= 4 events are
    mostly mb, so the M >= 4 rate is hardly affected). Delta is searched on the 0.1
    magnitude grid (the catalog binning) and minimises the mean squared difference of
    log10 N(>= m) per year between the shifted MD era and the ML era for
    m = 3.2, 3.3, ..., 4.0. A magnitude-dependent version (rate matching: the ML-era
    magnitude with the same yearly rate as MD-era magnitude m) is printed and plotted
    as well. This is not a magnitude conversion; it only measures the size of the shift.

Part 2 - Sensitivity of the test results (test period 2020+). Each variant changes ONE
thing of the main set-up; hyperparameters are frozen (LR C = 0.1, GB from
results/selected_params.json, no new search):
  main  train 2005-2015, valid 2016-2019, test fit on 2005-2019 (reproduces
        results/test_results.csv and results/declustered_results.csv)
  A     ML era only: train 2012-2016, valid 2017-2019, test fit on 2012-2019
        (climatology also from 2012-2019). The features are still computed from the
        full history, so n365 of early-2012 rows partly looks back into 2011.
  B     feature counts with M >= 3.8 (FEATURE_MC = 3.8; also changes mmax*, which only
        uses events >= FEATURE_MC); target and everything else unchanged
  C     magnitudes of MD-type events shifted by Delta (Part 1); table rebuilt and the
        catalog re-declustered (Gardner-Knopoff) for the mainshock target. The shift
        removes a few active cells (cells whose only pre-2020 M >= 4 events were MD-type),
        so the main set-up restricted to the same cells ("main_C_cells") is the fair
        reference for C.
For every variant: climatology, LR and GB on the raw target y and on the mainshock
target y_main (as in 09_declustered.py / 13_robustness.py), with BSS, ROC-AUC, PR-AUC
and the calibration ratio = mean forecast / observed event rate.
03_build_table.py is loaded with importlib and its module globals are changed
temporarily (try/finally); the file itself is not modified.

Inputs:
  data/processed/catalog_clean.parquet, data/processed/catalog_declustered.parquet,
  data/processed/table.parquet, results/selected_params.json,
  results/test_results.csv, results/validation_results.csv,
  results/declustered_results.csv (reproduction checks)
Outputs:
  results/catalog_homogeneity.csv          yearly table
  results/homogeneity_results.csv          variant results
  results/figures/17_magnitude_types.png
  results/figures/17_gr_by_era.png
  results/figures/17_homogeneity_sensitivity.png

Run from src/:  ../.venv/bin/python 16_catalog_homogeneity.py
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

from config import (DOWNLOAD_END, FEATURE_MC, FIGURES_DIR, HISTORY_START, HORIZON_DAYS,
                    PROCESSED_DIR, RESULTS_DIR, TARGET_MAG, TEST_START, TRAIN_START,
                    VALID_START)
from declustering import gardner_knopoff
from evaluation import FEATURES, evaluate, fit_climatology, predict_climatology
from models import gradient_boosting, logistic_regression, predict


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bt = _load("build_table", "03_build_table.py")
eda = _load("clean_eda", "02_clean_eda.py")

EPS = 1e-9
LR_C = 0.1
TYPES = ["md", "ml", "mb", "mw"]
MD_ERA = (2005, 2010)
ML_ERA = (2013, 2019)
FIT_MAGS = np.round(np.arange(3.2, 4.01, 0.1), 1)       # magnitudes used to fit Delta
DELTA_GRID = np.round(np.arange(-1.0, 0.51, 0.1), 1)
HIGH_FEATURE_MC = 3.8
SPLITS = {  # name -> (train start, valid start); test always starts at TEST_START
    "main": (TRAIN_START, VALID_START),
    "ml_era": ("2012-01-01", "2017-01-01"),
}


# ================================================================ part 1: documentation
def yearly_table(cat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, d in cat[cat.time >= HISTORY_START].groupby(cat.time.dt.year):
        big = d[d.mag >= FEATURE_MC - EPS]
        t = big.mag_type.str.lower()
        shares = {f"share_{k}": float((t == k).mean()) for k in TYPES}
        shares["share_other"] = float((~t.isin(TYPES)).mean())
        n4 = int((d.mag >= TARGET_MAG - EPS).sum())
        rows.append({"year": year, "n_m32": len(big), "n_m4": n4, "frac_m4": n4 / len(big),
                     "dominant_type": t.value_counts().idxmax(), **shares,
                     "mc_maxc": eda.mc_maxc(d.mag), "b_aki_mc32": eda.b_value(d.mag, FEATURE_MC)})
    return pd.DataFrame(rows)


def era_events(cat, era):
    y = cat.time.dt.year
    return cat[(y >= era[0]) & (y <= era[1])], era[1] - era[0] + 1


def cum_rate(mag, n_years, mags):
    """Yearly number of events with magnitude >= m, for each m in mags."""
    m = np.sort(np.asarray(mag, float))
    return (len(m) - np.searchsorted(m, np.asarray(mags) - EPS)) / n_years


def shift_md(mag, mag_type, delta):
    """Adds delta to the magnitudes of MD-type events (kept on the 0.1 grid)."""
    is_md = mag_type.str.lower().eq("md").to_numpy()
    out = np.asarray(mag, float) + np.where(is_md, delta, 0.0)
    return np.round(out / eda.BIN) * eda.BIN


def estimate_offset(cat):
    md, n_md = era_events(cat, MD_ERA)
    ml, n_ml = era_events(cat, ML_ERA)
    target = np.log10(cum_rate(ml.mag, n_ml, FIT_MAGS))
    obj = pd.Series({d: float(np.mean((np.log10(cum_rate(shift_md(md.mag, md.mag_type, d),
                                                         n_md, FIT_MAGS)) - target) ** 2))
                     for d in DELTA_GRID})
    return float(obj.idxmin()), obj


def rate_matched_offsets(cat, mags):
    """For each MD-era magnitude m: the ML-era magnitude with the same yearly rate
    N(>= m), minus m (log-linear interpolation of the ML-era cumulative curve)."""
    md, n_md = era_events(cat, MD_ERA)
    ml, n_ml = era_events(cat, ML_ERA)
    grid = np.round(np.arange(1.5, 7.01, 0.1), 1)
    log_ml = np.log10(np.maximum(cum_rate(ml.mag, n_ml, grid), 1e-9))
    log_md = np.log10(cum_rate(md.mag, n_md, mags))
    # log_ml decreases with magnitude -> interpolate on the reversed arrays
    return pd.Series(np.interp(log_md, log_ml[::-1], grid[::-1]) - mags, index=mags)


def plot_magnitude_types(yt, path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    x = yt.year.to_numpy()
    colors = {"md": "#8c6bb1", "ml": "#41ab5d", "mb": "#4C72B0", "mw": "#DD8452",
              "other": "#bbbbbb"}
    bottom = np.zeros(len(yt))
    for k, c in colors.items():
        v = yt[f"share_{k}"].to_numpy()
        axes[0].bar(x, v, bottom=bottom, color=c, label=k.upper() if k != "other" else "other",
                    width=0.85)
        bottom += v
    axes[0].set_ylabel(f"Share of M ≥ {FEATURE_MC} events")
    axes[0].set_title("EMSC magnitude type of M ≥ 3.2 events per year (Turkey region)",
                      pad=26)
    axes[0].legend(ncol=5, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                   borderaxespad=0.1, frameon=False)
    axes[0].set_ylim(0, 1)

    axes[1].semilogy(x, yt.n_m32, "o-", color="#555", label=f"M ≥ {FEATURE_MC}")
    axes[1].semilogy(x, yt.n_m4, "s-", color="#c0392b", label=f"M ≥ {TARGET_MAG}")
    axes[1].set_ylabel("Events per year")
    axes[1].legend(fontsize=9)
    axes[1].set_title("Yearly counts: M ≥ 3.2 halves after 2010, M ≥ 4 does not")

    axes[2].plot(x, yt.frac_m4, "o-", color="#c0392b")
    axes[2].set_ylabel(f"M ≥ {TARGET_MAG} / M ≥ {FEATURE_MC}")
    axes[2].set_title("Share of M ≥ 4 among M ≥ 3.2 events (≈ 10^(−0.8·b) if homogeneous)")
    axes[2].set_xlabel("Year (2026 up to 17 Dec)")
    for ax in axes:
        ax.axvline(2010.5, color="k", ls="--", lw=1)
        ax.axvspan(2019.5, x.max() + 0.5, color="#f4d03f", alpha=0.15)
        ax.grid(alpha=0.3, axis="y")
    axes[2].text(2010.6, axes[2].get_ylim()[1] * 0.95, "MD → ML", va="top", fontsize=9)
    axes[2].text(2019.6, axes[2].get_ylim()[1] * 0.95, "test period", va="top", fontsize=9)
    axes[2].set_xlim(x.min() - 0.6, x.max() + 0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gr_by_era(cat, delta, offsets, path):
    mags = np.round(np.arange(2.0, 6.51, 0.1), 1)
    md, n_md = era_events(cat, MD_ERA)
    ml, n_ml = era_events(cat, ML_ERA)
    md_shift = shift_md(md.mag, md.mag_type, delta)
    curves = [
        (md.mag, n_md, f"MD era {MD_ERA[0]}–{MD_ERA[1]}", "#8c6bb1", "o-"),
        (ml.mag, n_ml, f"ML era {ML_ERA[0]}–{ML_ERA[1]}", "#41ab5d", "s-"),
        (md_shift, n_md, f"MD era, MD-type mags {delta:+.1f}", "#8c6bb1", "--"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for mag, n, label, color, style in curves:
        mag = pd.Series(np.asarray(mag, float))
        b = eda.b_value(mag, FEATURE_MC)
        r4 = cum_rate(mag, n, [TARGET_MAG])[0]
        ax.semilogy(mags, cum_rate(mag, n, mags), style, color=color, ms=3.5,
                    label=f"{label}: b = {b:.2f}, M≥4 rate = {r4:.0f}/yr")
    ax.axvspan(FIT_MAGS[0], FIT_MAGS[-1], color="grey", alpha=0.12, label="range used for Δ")
    ax.set_xlabel("Magnitude m")
    ax.set_ylabel("Events per year with M ≥ m")
    ax.set_title("Cumulative Gutenberg-Richter by era (b with Mc = 3.2)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    ax.plot(offsets.index, offsets.values, "o-", color="#333", label="rate-matched offset")
    ax.axhline(delta, color="#8c6bb1", ls="--", label=f"constant Δ (MD-type only) = {delta:+.1f}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("MD-era magnitude m")
    ax.set_ylabel("ML-era magnitude with the same rate − m")
    ax.set_title("Diagnostic scale offset (not a conversion)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ================================================================ part 2: sensitivity
def decluster(cat):
    """is_mainshock (Gardner-Knopoff on M >= FEATURE_MC events), as in 09_declustered."""
    sub = cat[cat.mag >= FEATURE_MC - EPS]
    flag = pd.Series(False, index=cat.index)
    flag.loc[sub.index] = gardner_knopoff(sub).is_mainshock.to_numpy()
    return flag


def window_target(events, table):
    """1 if any of `events` falls in the row's cell during [week, week + HORIZON_DAYS);
    same arithmetic as build_table / 09_declustered.weekly_target."""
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
    return ((P[il, io, t + HORIZON_DAYS] - P[il, io, t]) > 0).astype(np.int8)


def make_table(cat, is_mainshock, feature_mc=FEATURE_MC):
    """Builds the cell × week table (FEATURE_MC of 03_build_table changed temporarily)
    and adds the mainshock target y_main."""
    saved = bt.FEATURE_MC
    bt.FEATURE_MC = feature_mc
    try:
        table = bt.build_table(cat[["event_id", "time", "lat", "lon", "depth", "mag",
                                    "mag_type"]])
    finally:
        bt.FEATURE_MC = saved
    big = cat.mag >= TARGET_MAG - EPS
    assert np.array_equal(window_target(cat[big], table), table.y.to_numpy())
    table["y_main"] = window_target(cat[big & is_mainshock], table)
    return table


def split(table, train_start, valid_start):
    """Train < validation < test; a row belongs to a period only if its whole target
    window [week, week + HORIZON_DAYS) lies inside it (evaluation.time_split logic)."""
    end = table.week + pd.Timedelta(days=HORIZON_DAYS)
    train = table[(table.week >= train_start) & (end <= valid_start)]
    valid = table[(table.week >= valid_start) & (end <= TEST_START)]
    test = table[table.week >= TEST_START]
    return train, valid, test


def score(fit_rows, eval_rows, target, gb_params):
    fit = fit_rows.assign(y=fit_rows[target])
    ev = eval_rows.assign(y=eval_rows[target])
    p_clim = predict_climatology(fit_climatology(fit), ev)
    forecasts = {"Climatology": p_clim}
    for name, model in [("Logistic regression", logistic_regression(LR_C)),
                        ("Gradient boosting", gradient_boosting(**gb_params))]:
        forecasts[name] = predict(model.fit(fit[FEATURES], fit.y), ev)
    out = {}
    for name, p in forecasts.items():
        r = evaluate(ev.y, p, p_clim)
        r["calib_ratio"] = r["mean_forecast"] / r["event_rate"]
        out[name] = r
    return out


def run_variant(variant, description, table, split_name, gb_params):
    train, valid, test = split(table, *SPLITS[split_name])
    rows = []
    for period, fit_rows, ev_rows in [("validation", train, valid),
                                      ("test", pd.concat([train, valid]), test)]:
        for target, col in [("raw", "y"), ("mainshock", "y_main")]:
            for model, r in score(fit_rows, ev_rows, col, gb_params).items():
                rows.append({"variant": variant, "description": description, "period": period,
                             "target": target, "model": model,
                             "fit_start": fit_rows.week.min().date(),
                             "fit_end": fit_rows.week.max().date(),
                             "n_fit_rows": len(fit_rows),
                             "fit_event_rate": float(fit_rows[col].mean()),
                             **{k: r[k] for k in ["brier", "bss", "roc_auc", "pr_auc",
                                                  "mean_forecast", "event_rate",
                                                  "calib_ratio"]},
                             "n_rows": len(ev_rows)})
    res = pd.DataFrame(rows)
    t = res[res.period == "test"].set_index(["target", "model"])
    print(f"{variant:16s} fit {t.fit_start.iloc[0]}..{t.fit_end.iloc[0]} | test BSS raw "
          f"LR={t.bss['raw', 'Logistic regression']:.3f} GB={t.bss['raw', 'Gradient boosting']:.3f}"
          f" | main LR={t.bss['mainshock', 'Logistic regression']:.4f} "
          f"GB={t.bss['mainshock', 'Gradient boosting']:.4f} | calib raw "
          f"Clim={t.calib_ratio['raw', 'Climatology']:.2f} "
          f"LR={t.calib_ratio['raw', 'Logistic regression']:.2f} "
          f"GB={t.calib_ratio['raw', 'Gradient boosting']:.2f}", flush=True)
    return res


def check_main(results):
    main = results[results.variant == "main"]
    cols = ["bss", "roc_auc", "pr_auc", "event_rate"]
    for name, period in [("test_results.csv", "test"), ("validation_results.csv", "validation")]:
        ref = pd.read_csv(RESULTS_DIR / name, index_col="model")
        got = main[(main.period == period) & (main.target == "raw")].set_index("model")
        d = (got[cols] - ref.loc[got.index, cols]).abs().max().max()
        print(f"main vs results/{name}: max abs difference {d:.2e}")
        assert d < 1e-9
    ref = pd.read_csv(RESULTS_DIR / "declustered_results.csv")
    ref = ref[ref.scenario == "declustered"].set_index(["period", "model"])
    got = main[main.target == "mainshock"].set_index(["period", "model"])
    d = (got[cols] - ref.loc[got.index, cols]).abs().max().max()
    print(f"main vs results/declustered_results.csv: max abs difference {d:.2e}")
    assert d < 1e-9


def plot_sensitivity(results, labels, path):
    test = results[results.period == "test"]
    variants = list(labels)
    x = np.arange(len(variants))
    models = [("Climatology", "#999999"), ("Logistic regression", "#4C72B0"),
              ("Gradient boosting", "#DD8452")]
    panels = [("bss", "raw", "Test BSS, raw target (all M≥4)"),
              ("bss", "mainshock", "Test BSS, mainshock target"),
              ("calib_ratio", "raw", "Calibration on test, raw target"),
              ("calib_ratio", "mainshock", "Calibration on test, mainshock target")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, (metric, target, title) in zip(axes.ravel(), panels):
        ms = models if metric == "calib_ratio" else models[1:]
        w = 0.8 / len(ms)
        for k, (model, color) in enumerate(ms):
            vals = [test[(test.variant == v) & (test.target == target)
                         & (test.model == model)][metric].iloc[0] for v in variants]
            bars = ax.bar(x + (k - (len(ms) - 1) / 2) * w, vals, w, color=color, label=model)
            ax.bar_label(bars, fmt="%.3f" if metric == "bss" else "%.2f", fontsize=7.5,
                         padding=2)
        ax.axhline(1 if metric == "calib_ratio" else 0, color="k", lw=0.8,
                   ls="--" if metric == "calib_ratio" else "-")
        ax.set_xticks(x, [labels[v] for v in variants], fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if metric == "calib_ratio":
            ax.set_ylabel("Mean forecast / observed rate")
            ax.set_ylim(0, 1.25)
        else:
            ax.set_ylabel("Brier skill score vs climatology")
    axes[0, 1].set_ylim(-0.03, 0.03)
    axes[0, 0].legend(*axes[1, 0].get_legend_handles_labels(), fontsize=8.5,
                      loc="lower right", framealpha=0.95)
    fig.suptitle("Sensitivity to the 2011 magnitude-type change (test 2020–2026, frozen "
                 "hyperparameters)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ================================================================ main
def main():
    t0 = time.time()
    clean = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    decl = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    assert np.array_equal(clean.event_id.to_numpy(), decl.event_id.to_numpy())
    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)
    assert params["Logistic regression"]["C"] == LR_C
    gb_params = params["Gradient boosting"]

    print("=== Part 1: documentation ===")
    yt = yearly_table(clean)
    yt.to_csv(RESULTS_DIR / "catalog_homogeneity.csv", index=False)
    print(yt.round(3).to_string(index=False))
    delta, obj = estimate_offset(clean)
    print(f"\nConstant offset (MD-type magnitudes + Delta), fit on M {FIT_MAGS[0]}-{FIT_MAGS[-1]}:"
          f" Delta = {delta:+.1f}\n  objective (mean squared log10 rate difference): "
          + " ".join(f"{d:+.1f}:{v:.4f}" for d, v in obj.items()))
    offsets = rate_matched_offsets(clean, np.round(np.arange(3.2, 4.81, 0.1), 1))
    print("Rate-matched offset (ML-era magnitude with the same rate - MD-era magnitude):\n  "
          + " ".join(f"{m}:{v:+.2f}" for m, v in offsets.items()))
    for name, era in [("MD era", MD_ERA), ("ML era", ML_ERA)]:
        d, n = era_events(clean, era)
        print(f"{name} {era}: Mc(MAXC) = {eda.mc_maxc(d.mag)}, b(Mc=3.2) = "
              f"{eda.b_value(d.mag, FEATURE_MC):.2f}, M>=3.2 {cum_rate(d.mag, n, [3.2])[0]:.0f}/yr, "
              f"M>=4 {cum_rate(d.mag, n, [4.0])[0]:.0f}/yr")
    plot_magnitude_types(yt, FIGURES_DIR / "17_magnitude_types.png")
    plot_gr_by_era(clean, delta, offsets, FIGURES_DIR / "17_gr_by_era.png")

    print("\n=== Part 2: sensitivity ===")
    main_mainshock = decl.is_mainshock.fillna(False).astype(bool)
    assert decluster(clean).equals(main_mainshock), "re-declustering does not reproduce 09"
    table_main = make_table(clean, main_mainshock)
    ref = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    pd.testing.assert_frame_equal(table_main.drop(columns="y_main"), ref, check_dtype=False)
    print("main table identical to data/processed/table.parquet")
    table_b = make_table(clean, main_mainshock, feature_mc=HIGH_FEATURE_MC)
    shifted = clean.assign(mag=shift_md(clean.mag, clean.mag_type, delta))
    shifted_mainshock = decluster(shifted)
    table_c = make_table(shifted, shifted_mainshock)
    n_md4 = int(((clean.mag_type.str.lower() == "md") & (clean.mag >= TARGET_MAG - EPS)).sum())
    n_md4_after = int(((shifted.mag_type.str.lower() == "md")
                       & (shifted.mag >= TARGET_MAG - EPS)).sum())
    c_cells = set(table_c.cell)
    assert c_cells <= set(table_main.cell)
    table_main_c = table_main[table_main.cell.isin(c_cells)].reset_index(drop=True)
    keys = ["cell", "week"]
    both = table_main_c.merge(table_c, on=keys, suffixes=("", "_c"))
    pre, post = both[both.week < TEST_START], both[both.week >= TEST_START]
    print(f"C: {n_md4} MD-type events with M >= 4 before the shift, {n_md4_after} after; "
          f"active cells {table_main.cell.nunique()} -> {len(c_cells)} (cells whose only "
          f"pre-2020 M >= 4 events were MD-type drop out)\n"
          f"   same cells: positive rate before 2020 y {pre.y.mean():.4f} -> {pre.y_c.mean():.4f}, "
          f"y_main {pre.y_main.mean():.4f} -> {pre.y_main_c.mean():.4f}; test rows with a "
          f"different y: {(post.y != post.y_c).sum()}, y_main: {(post.y_main != post.y_main_c).sum()}")

    labels = {
        "main": "main\nfit 2005–19",
        "A_ml_era": "A: ML era only\nfit 2012–19",
        "B_feature_mc_3.8": "B: feature counts\nM ≥ 3.8",
        "main_C_cells": f"main on C's\n{len(c_cells)} cells",
        "C_md_shift": f"C: MD-type mags\nshifted {delta:+.1f}",
    }
    results = pd.concat([
        run_variant("main", "main set-up", table_main, "main", gb_params),
        run_variant("A_ml_era", "train 2012-2016, valid 2017-2019, test fit 2012-2019",
                    table_main, "ml_era", gb_params),
        run_variant("B_feature_mc_3.8", f"feature counts with M >= {HIGH_FEATURE_MC}",
                    table_b, "main", gb_params),
        run_variant("main_C_cells", f"main set-up restricted to the {len(c_cells)} active "
                    "cells of variant C (reference for C)", table_main_c, "main", gb_params),
        run_variant("C_md_shift", f"MD-type magnitudes shifted by {delta:+.1f}, re-declustered",
                    table_c, "main", gb_params),
    ], ignore_index=True)
    results.to_csv(RESULTS_DIR / "homogeneity_results.csv", index=False)
    check_main(results)
    plot_sensitivity(results, labels, FIGURES_DIR / "17_homogeneity_sensitivity.png")
    test = results[results.period == "test"].pivot_table(
        index=["variant", "model"], columns="target", values=["bss", "calib_ratio", "roc_auc"])
    print("\n" + test.round(4).to_string())
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
