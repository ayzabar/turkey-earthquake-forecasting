"""Step 20: Generalisation experiment - the same method in California.

Question: are the three Turkey results
  (1) the ML models beat climatology, thanks to clustering (aftershocks),
  (2) logistic regression ~ gradient boosting,
  (3) no skill for mainshocks (Gardner-Knopoff declustered target),
specific to Turkey, or do they also hold in California (the standard test region of
earthquake forecasting research, CSEP/RELM), where the ANSS catalog has a much lower
magnitude of completeness?

Steps (Turkey code is reused, its files are NOT modified):
  1. Download: USGS ComCat FDSN, 32-42°N, 125-114°W, 1995-01-01 .. 2026-12-17, M >= 2.0
     (download_chunk of 01_download_data.py with its REGION global changed temporarily).
     The service returns at most 20 000 events per request, so the number of events is
     first asked with the /count endpoint and the period is split (year -> month ->
     halves) until every request is below the limit. Skipped if the raw file exists.
  2. Cleaning with clean() of 02_clean_eda.py (duplicates, 0.1 binning, region).
     Mc: yearly MAXC + 0.2 (02_clean_eda.mc_maxc) and the stability of the Aki b-value;
     Mc = the larger of (max yearly MAXC Mc since HISTORY_START) and (smallest Mc with
     |b(Mc + 0.1) - b(Mc)| <= 0.03, Cao & Gao 2002), as for Turkey ("conservative Mc
     valid for every year"). The download starts at M 2.0, so MAXC cannot go below 2.2.
     Yearly counts, M >= 4 / M >= Mc ratio and magnitude-type shares are written out.
  3. Cell x week table with 03_build_table.build_table (module globals REGION,
     FEATURE_MC, HISTORY_START changed temporarily with try/finally, as in
     13_robustness.py). Same target (M >= 4.0 in [t, t + 7 d), 1° cells), same features,
     same active-cell rule, same split (train 2005-2015 / valid 2016-2019 / test 2020+).
  4. Models: climatology, LR (C = 0.1) and GB (results/selected_params.json) - the
     FROZEN Turkey recipe is the main result. Validation: fit on train, evaluate on
     valid; test: fit on train + valid, evaluate on test, once. Targets: raw y and the
     Gardner-Knopoff mainshock target y_main (features unchanged, 09_declustered.py).
     As a secondary check the 05_train_models.py grids are searched again on the
     California validation period ("reselected" rows).
     Yearly test BSS, the share of the Brier-score gain per year and the largest test
     sequences are reported.
  5. ETAS benchmark: run_fit / forecast of 10_etas.py with REGION and FEATURE_MC
     changed temporarily (fit 2005-2015 -> validation, fit 2005-2019 -> test). With
     Mc 2.4 the fits have 52 M and 70 M event pairs and take ~14 minutes together
     (peak memory ~9 GB), so ETAS only runs with the --etas flag; without it the ETAS
     rows are copied from the existing results/california_results.csv (if present).

Inputs:  data/raw/catalog_california.csv (downloaded if missing),
         results/selected_params.json, results/test_results.csv,
         results/declustered_results.csv
Outputs: data/processed/california_catalog.parquet   (clean catalog + is_mainshock)
         data/processed/california_table.parquet     (table + y_main)
         results/california_catalog_summary.csv, results/california_results.csv
         results/figures/21_california_map.png, 21_turkey_vs_california.png,
         results/figures/21_california_bss_by_year.png

Run from src/:  ../.venv/bin/python 20_california.py            (~1 min, ETAS rows reused)
                ../.venv/bin/python 20_california.py --etas     (+ ETAS fits, ~15 min)
                ../.venv/bin/python 20_california.py download   (download only)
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
import requests

from config import (FIGURES_DIR, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, TARGET_MAG,
                    TEST_START, VALID_START)
from evaluation import FEATURES, evaluate, fit_climatology, predict_climatology, time_split
from models import gradient_boosting, logistic_regression, predict


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dl = load_module("download_data", "01_download_data.py")
eda = load_module("clean_eda", "02_clean_eda.py")
bt = load_module("build_table", "03_build_table.py")
dc = load_module("declustered", "09_declustered.py")
tm = load_module("train_models", "05_train_models.py")

EPS = 1e-9
CA_REGION = {"lat_min": 32.0, "lat_max": 42.0, "lon_min": -125.0, "lon_max": -114.0}
CA_DOWNLOAD_START = "1995-01-01"
CA_DOWNLOAD_END = "2026-12-17"
CA_MIN_MAG = 2.0
CA_HISTORY_START = "2000-01-01"   # same feature history start as Turkey
RAW_PATH = RAW_DIR / "catalog_california.csv"
CATALOG_PATH = PROCESSED_DIR / "california_catalog.parquet"
TABLE_PATH = PROCESSED_DIR / "california_table.parquet"
COUNT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/count"
LR_C = 0.1
MODELS = ["Climatology", "Logistic regression", "Gradient boosting"]
COLORS = {"Climatology": "#999999", "Logistic regression": "#4C72B0",
          "Gradient boosting": "#DD8452", "ETAS": "#55A868"}


class ca_globals:
    """Context manager: temporarily sets module globals of the reused Turkey scripts to
    the California set-up (the files themselves are not modified)."""
    SETTINGS = {
        dl: {"REGION": CA_REGION, "DOWNLOAD_MIN_MAG": CA_MIN_MAG},
        eda: {"REGION": CA_REGION},
        bt: {"REGION": CA_REGION, "HISTORY_START": CA_HISTORY_START},
        dc: {"HISTORY_START": CA_HISTORY_START},
        dc.build_table_mod: {"REGION": CA_REGION, "HISTORY_START": CA_HISTORY_START},
    }

    def __init__(self, feature_mc=None):
        self.extra = {} if feature_mc is None else {bt: {"FEATURE_MC": feature_mc},
                                                    dc: {"FEATURE_MC": feature_mc}}

    def __enter__(self):
        self.saved = []
        for group in (self.SETTINGS, self.extra):
            for mod, values in group.items():
                for k, v in values.items():
                    self.saved.append((mod, k, getattr(mod, k)))
                    setattr(mod, k, v)

    def __exit__(self, *exc):
        for mod, k, v in reversed(self.saved):
            setattr(mod, k, v)


# ---------------------------------------------------------------- 1. download
def count_events(start: pd.Timestamp, end: pd.Timestamp) -> int:
    params = {"starttime": start.strftime("%Y-%m-%d"), "endtime": end.strftime("%Y-%m-%d"),
              "minlatitude": CA_REGION["lat_min"], "maxlatitude": CA_REGION["lat_max"],
              "minlongitude": CA_REGION["lon_min"], "maxlongitude": CA_REGION["lon_max"],
              "minmagnitude": CA_MIN_MAG}
    for attempt in range(5):
        try:
            r = requests.get(COUNT_URL, params=params, timeout=60)
            r.raise_for_status()
            return int(r.text.strip())
        except (requests.RequestException, ValueError) as e:
            print(f"  count error ({e}), retrying...")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not count events {start} - {end}")


def split_period(start, end):
    """Year -> months -> halves (by time) until a period is below the request limit."""
    if (end - start) > pd.Timedelta(days=40):
        bounds = sorted(set([start, end] + list(pd.date_range(start, end, freq="MS"))))
    else:
        bounds = [start, start + (end - start) / 2, end]
    return list(zip(bounds[:-1], bounds[1:]))


def download_period(start, end, chunks):
    n = count_events(start, end)
    time.sleep(0.5)
    if n >= dl.MAX_EVENTS * 0.9:
        for s, e in split_period(start, end):
            download_period(s, e, chunks)
        return
    df = dl.download_chunk("usgs", start.strftime("%Y-%m-%dT%H:%M:%S"),
                           end.strftime("%Y-%m-%dT%H:%M:%S")) if n else pd.DataFrame()
    if len(df) >= dl.MAX_EVENTS:
        raise RuntimeError(f"chunk {start} hit the request limit")
    print(f"usgs {start} -> {end}: {len(df)} events (count {n})", flush=True)
    chunks.append(df)
    time.sleep(1)


def download():
    if RAW_PATH.exists():
        print(f"{RAW_PATH.name} exists, not downloading again")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    years = pd.date_range(CA_DOWNLOAD_START, CA_DOWNLOAD_END, freq="YS")
    bounds = sorted(set([pd.Timestamp(CA_DOWNLOAD_START), pd.Timestamp(CA_DOWNLOAD_END)]
                        + list(years)))
    chunks = []
    with ca_globals():
        for start, end in zip(bounds[:-1], bounds[1:]):
            download_period(start, end, chunks)
    catalog = pd.concat([c for c in chunks if len(c)], ignore_index=True)
    catalog = catalog.drop_duplicates("event_id")
    catalog.to_csv(RAW_PATH, index=False)
    print(f"-> {RAW_PATH} ({len(catalog)} events)")



# ---------------------------------------------------------------- 2. cleaning and Mc
def clean_catalog() -> pd.DataFrame:
    with ca_globals():
        cat = eda.clean("california")
    cat["mag_type"] = cat.mag_type.fillna("unknown").astype(str).str.lower()
    return cat


def b_stable_mc(b_table: pd.Series, tol: float = 0.03, span: int = 5) -> float:
    """Smallest Mc whose b-value differs by at most tol from the mean b-value of the next
    `span` Mc steps (b-value stability, in the spirit of Cao & Gao 2002 and Woessner &
    Wiemer 2005)."""
    b = b_table.to_numpy()
    for i in range(len(b) - span):
        if abs(b[i] - b[i + 1: i + 1 + span].mean()) <= tol:
            return float(b_table.index[i])
    return float("nan")


def choose_mc(cat: pd.DataFrame):
    yearly = eda.yearly_mc(cat[cat.time >= CA_HISTORY_START])
    recent = cat[cat.time >= eda.EDA_START]
    b_table = pd.Series({m: eda.b_value(recent.mag, m)
                         for m in np.arange(2.0, 3.85, 0.1).round(1)}, name="b")
    mc_b = b_stable_mc(b_table)
    mc = round(max(float(yearly.max()), mc_b), 1)
    print(f"Pooled MAXC Mc (since 2005) = {eda.mc_maxc(recent.mag)}; yearly MAXC Mc since "
          f"{CA_HISTORY_START[:4]}: min {yearly.min()}, max {yearly.max()}")
    print("b-value vs Mc (since 2005):\n" + b_table.round(3).to_string())
    print(f"b-stability Mc = {mc_b}; selected feature Mc = {mc}, "
          f"b(Mc) = {b_table.get(mc, np.nan):.3f}")
    # Spatial check: MAXC Mc per 1° cell with enough events (since 2005)
    with ca_globals():
        cells = bt.assign_cells(recent)
    per_cell = cells.groupby(["i_lat", "i_lon"]).mag.agg(["size", eda.mc_maxc])
    per_cell = per_cell[per_cell["size"] >= 300]
    print(f"Per-cell MAXC Mc (cells with >= 300 events since 2005, n = {len(per_cell)}): "
          + per_cell.mc_maxc.value_counts().sort_index().to_dict().__repr__())
    high = per_cell[per_cell.mc_maxc > mc].reset_index()
    if len(high):
        high["lat0"] = CA_REGION["lat_min"] + high.i_lat
        high["lon0"] = CA_REGION["lon_min"] + high.i_lon
        print("  cells with MAXC Mc above the selected Mc (lower-left corner):\n"
              + high[["lat0", "lon0", "size", "mc_maxc"]].to_string(index=False))
    return mc, b_table


def catalog_summary(cat: pd.DataFrame, mc: float) -> pd.DataFrame:
    """Yearly counts, Mc, b-value and magnitude-type shares (M >= Mc and M >= 4)."""
    above_all = cat[cat.mag >= mc - EPS]
    main_types = list(above_all.mag_type.value_counts().index[:4])
    rows = []
    for year, d in cat.groupby(cat.time.dt.year):
        above, m4 = d[d.mag >= mc - EPS], d[d.mag >= TARGET_MAG - EPS]
        r = {"year": year, "n_m2": len(d), "n_mc": len(above), "n_m4": len(m4),
             "ratio_m4_to_mc": len(m4) / max(len(above), 1),
             "mc_maxc": eda.mc_maxc(d.mag), "b_aki_at_mc": eda.b_value(d.mag, mc),
             "dominant_type_mc": above.mag_type.mode().iloc[0] if len(above) else "",
             "dominant_type_m4": m4.mag_type.mode().iloc[0] if len(m4) else ""}
        shares = above.mag_type.value_counts(normalize=True)
        for t in main_types:
            r[f"share_mc_{t}"] = float(shares.get(t, 0.0))
        r["share_mc_other"] = 1.0 - sum(r[f"share_mc_{t}"] for t in main_types)
        shares4 = m4.mag_type.value_counts(normalize=True)
        r["share_m4_mw"] = float(shares4.get("mw", 0.0) + shares4.get("mww", 0.0)
                                 + shares4.get("mwr", 0.0))
        r["share_m4_ml"] = float(shares4.get("ml", 0.0))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.insert(1, "feature_mc", mc)
    return out


# ---------------------------------------------------------------- 3. table
def build_ca_table(cat: pd.DataFrame, mc: float):
    """Gardner-Knopoff declustering (M >= Mc, whole catalog) and the cell x week table
    with the raw target y and the mainshock target y_main (09_declustered.py logic)."""
    with ca_globals(feature_mc=mc):
        t0 = time.time()
        dec = dc.decluster_catalog(cat)
        print(f"Declustering: {time.time() - t0:.0f} s")
        table = bt.build_table(cat[["event_id", "time", "lat", "lon", "depth", "mag",
                                    "mag_type"]])
        big = dec[dec.mag >= TARGET_MAG - EPS]
        assert np.array_equal(dc.weekly_target(big, table), table.y.to_numpy()), \
            "target recomputation does not match the table"
        table["y_main"] = dc.weekly_target(big[big.is_mainshock.fillna(False).astype(bool)],
                                           table)
        assert (table.y_main <= table.y).all()
    sub = dec[dec.mag >= mc - EPS]
    s4 = sub[sub.mag >= TARGET_MAG - EPS]
    print(f"Mainshock share: M >= {mc}: {sub.is_mainshock.mean():.1%}, "
          f"M >= {TARGET_MAG}: {s4.is_mainshock.mean():.1%} ({s4.is_mainshock.sum()} of {len(s4)})")
    return dec, table


# ---------------------------------------------------------------- 4. models
def score_all(table: pd.DataFrame, params: dict, label: str, n_cells: int):
    """Validation (fit train) and test (fit train + valid) for both targets."""
    train, valid, test = time_split(table)
    rows, fc_test = [], {}
    for period, fit_rows, ev_rows in [("validation", train, valid),
                                      ("test", pd.concat([train, valid]), test)]:
        for target, col in [("raw", "y"), ("mainshock", "y_main")]:
            res, fc, y = dc.fit_and_score(fit_rows, ev_rows, col, params)
            if period == "test":
                fc_test[target] = (fc, y)
            for model, r in res.items():
                rows.append({"region": "California", "params": label, "period": period,
                             "year": np.nan, "target": target, "model": model,
                             "bss": r["bss"], "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"],
                             "event_rate": r["event_rate"], "n_rows": r["n_rows"],
                             "n_cells": n_cells, "n_pos": int(ev_rows[col].sum())})
    return rows, fc_test


def yearly_scores(test: pd.DataFrame, fc_test: dict, n_cells: int):
    """Test BSS per year and the share of the total Brier-score gain (sum over rows of
    (p_clim - y)^2 - (p_model - y)^2) that comes from each year."""
    years = test.week.dt.year.to_numpy()
    rows = []
    for target, (fc, y) in fc_test.items():
        clim = fc["Climatology"]
        for model in MODELS[1:]:
            p = fc[model]
            gain = (clim - y) ** 2 - (p - y) ** 2
            for yr in np.unique(years):
                m = years == yr
                r = evaluate(y[m], p[m], clim[m]) if 0 < y[m].sum() < m.sum() else \
                    {"bss": np.nan, "roc_auc": np.nan, "pr_auc": np.nan,
                     "event_rate": float(y[m].mean())}
                rows.append({"region": "California", "params": "turkey_frozen",
                             "period": "test_year", "year": int(yr), "target": target,
                             "model": model, "bss": r["bss"], "roc_auc": r["roc_auc"],
                             "pr_auc": r["pr_auc"], "event_rate": r["event_rate"],
                             "n_rows": int(m.sum()), "n_cells": n_cells,
                             "n_pos": int(y[m].sum()),
                             "gain_share": float(gain[m].sum() / gain.sum())})
            m = years > years.min()   # whole test period without its first year
            r = evaluate(y[m], p[m], clim[m])
            rows.append({"region": "California", "params": "turkey_frozen",
                         "period": f"test_excl_{years.min()}", "year": np.nan,
                         "target": target, "model": model, "bss": r["bss"],
                         "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"],
                         "event_rate": r["event_rate"], "n_rows": int(m.sum()),
                         "n_cells": n_cells, "n_pos": int(y[m].sum()),
                         "gain_share": float(gain[m].sum() / gain.sum())})
    return rows


def reselect(table: pd.DataFrame):
    """Hyperparameter search of 05_train_models.py (same grids, same tie rule) on the
    California validation period, raw target."""
    train, valid, _ = time_split(table)
    p_clim = predict_climatology(fit_climatology(train), valid)
    best = {}
    t0 = time.time()
    for name, builder, g in [("Logistic regression", logistic_regression, tm.LR_GRID),
                             ("Gradient boosting", gradient_boosting, tm.GB_GRID)]:
        for params in tm.grid(g):
            model = builder(**params).fit(train[FEATURES], train.y)
            bss = evaluate(valid.y, predict(model, valid), p_clim)["bss"]
            if name not in best or bss > best[name][1] + tm.MIN_GAIN:
                best[name] = (params, bss)
    print(f"Re-selection on California validation ({time.time() - t0:.0f} s):")
    for name, (params, bss) in best.items():
        print(f"  {name}: {params} validation BSS = {bss:.4f}")
    return {name: params for name, (params, _) in best.items()}


def run_etas(cat: pd.DataFrame, table: pd.DataFrame, mc: float, n_cells: int):
    """Space-time ETAS of 10_etas.py (run_fit + forecast, module globals REGION and
    FEATURE_MC changed temporarily): fit on 2005-2015 -> validation, fit on 2005-2019
    -> test; scored against the climatology of the same target, as in 10_etas.py."""
    et = load_module("etas_script", "10_etas.py")
    saved = (et.REGION, et.FEATURE_MC)
    et.REGION, et.FEATURE_MC = CA_REGION, mc
    rows = []
    try:
        cat_mc = cat[cat.mag >= mc - EPS].reset_index(drop=True)
        cat_e = cat_mc[cat_mc.time >= CA_HISTORY_START].reset_index(drop=True)
        train, valid, test = time_split(table)
        for name, t1, t2, period in et.FITS:
            t0 = time.time()
            summary, par, b, bg = et.run_fit(name, t1, t2, cat_mc, cat_e)
            ev = valid if period == "valid" else test
            fit_rows = train if period == "valid" else pd.concat([train, valid])
            _, p, _ = et.forecast(ev, par, b, bg, cat_e)
            for target, col in [("raw", "y"), ("mainshock", "y_main")]:
                p_clim = predict_climatology(fit_climatology(fit_rows.assign(y=fit_rows[col])), ev)
                r = evaluate(ev[col].to_numpy(), p, p_clim)
                rows.append({"region": "California", "params": "etas",
                             "period": "validation" if period == "valid" else "test",
                             "year": np.nan, "target": target, "model": "ETAS",
                             "bss": r["bss"], "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"],
                             "event_rate": r["event_rate"], "n_rows": len(ev),
                             "n_cells": n_cells, "n_pos": int(ev[col].sum())})
            print(f"  ETAS {name}: mean forecast {p.mean():.4f} vs event rate "
                  f"{ev.y.mean():.4f}; {time.time() - t0:.0f} s", flush=True)
    finally:
        et.REGION, et.FEATURE_MC = saved
    return rows


def turkey_etas_rows():
    d = pd.read_csv(RESULTS_DIR / "etas_results.csv")
    d = d[d.model == "ETAS"].copy()
    n_cells = pd.read_parquet(PROCESSED_DIR / "table.parquet", columns=["cell"]).cell.nunique()
    d["region"], d["params"], d["year"], d["n_cells"] = "Turkey", "etas", np.nan, n_cells
    d["n_pos"] = (d.event_rate * d.n_rows).round().astype(int)
    return d.drop(columns=["brier", "mean_forecast"]).to_dict("records")


def turkey_rows():
    d = pd.read_csv(RESULTS_DIR / "declustered_results.csv")
    d = d[d.scenario.isin(["raw", "declustered"])].copy()
    ref = pd.read_csv(RESULTS_DIR / "test_results.csv", index_col="model")
    raw_test = d[(d.scenario == "raw") & (d.period == "test")].set_index("model")
    assert (raw_test.bss - ref.loc[raw_test.index, "bss"]).abs().max() < 1e-9
    n_cells = pd.read_parquet(PROCESSED_DIR / "table.parquet", columns=["cell"]).cell.nunique()
    d["target"] = d.scenario.map({"raw": "raw", "declustered": "mainshock"})
    d["region"], d["params"], d["year"], d["n_cells"] = "Turkey", "turkey_frozen", np.nan, n_cells
    d["n_pos"] = (d.event_rate * d.n_rows).round().astype(int)
    return d.drop(columns="scenario").to_dict("records")


def test_sequences(dec: pd.DataFrame, test: pd.DataFrame, fc_test: dict):
    """Which earthquake sequences produce the positive test rows? Each positive row is
    assigned to the Gardner-Knopoff cluster of its largest M >= 4 event."""
    ev = dec[(dec.mag >= TARGET_MAG - EPS) & (dec.time >= TEST_START)].copy()
    with ca_globals():
        ev = bt.assign_cells(ev)
        n_lon = bt.grid_shape()[1]
    ev["cell"] = ev.i_lat * n_lon + ev.i_lon
    ev["week"] = ev.time.dt.normalize() - pd.to_timedelta(ev.time.dt.day_of_week, unit="D")
    fc, y = fc_test["raw"]
    t = test[["cell", "week", "y"]].copy()
    t["gain_lr"] = ((fc["Climatology"] - y) ** 2 - (fc["Logistic regression"] - y) ** 2)
    pos = t[t.y == 1]
    top = (ev.sort_values("mag", ascending=False).merge(pos, on=["cell", "week"])
           .drop_duplicates(["cell", "week"]))
    assert len(top) == len(pos)
    by_id = dec.set_index("event_id")
    seq = top.groupby("cluster_mainshock").agg(n_pos_rows=("week", "size"),
                                               gain_lr_pos=("gain_lr", "sum"))
    seq["share_pos_rows"] = seq.n_pos_rows / len(pos)
    seq["share_gain_lr"] = seq.gain_lr_pos / t.gain_lr.sum()
    ms = by_id.loc[seq.index, ["time", "mag", "lat", "lon"]]
    seq = seq.join(ms).sort_values("n_pos_rows", ascending=False)
    print(f"\nTest positive rows: {len(pos)}; total LR Brier gain {t.gain_lr.sum():.3f}. "
          "Largest sequences (cluster mainshock):")
    print(seq.head(10).to_string(float_format=lambda v: f"{v:.3f}"))
    big = dec[(dec.time >= "2019-07-01") & (dec.mag >= 5.8)]
    print("\nM >= 5.8 events since July 2019:")
    for _, e in big.iterrows():
        tag = "mainshock" if e.is_mainshock else f"in cluster of {e.cluster_mainshock}"
        print(f"  {e.time:%Y-%m-%d} M{e.mag:.1f} ({e.lat:.2f}, {e.lon:.2f}) {e.mag_type} {tag}")
    return seq


# ---------------------------------------------------------------- figures
def plot_map(cat: pd.DataFrame, table: pd.DataFrame, mc: float, path):
    d = cat[(cat.time >= "2005-01-01") & (cat.mag >= mc - EPS)]
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    sc = ax.scatter(d.lon, d.lat, s=(d.mag - mc + 0.4) ** 2.5, c=d.depth.clip(0, 30),
                    cmap="viridis_r", alpha=0.3, linewidths=0, rasterized=True)
    for _, c in table[["i_lat", "i_lon"]].drop_duplicates().iterrows():
        ax.add_patch(plt.Rectangle((CA_REGION["lon_min"] + c.i_lon,
                                    CA_REGION["lat_min"] + c.i_lat), 1, 1, fill=False,
                                   edgecolor="#c0392b", lw=0.9))
    big = d[d.mag >= 6.0]
    ax.scatter(big.lon, big.lat, s=160, marker="*", c="#c0392b", edgecolors="k", lw=0.6,
               zorder=3, label="M ≥ 6.0")
    for _, e in big.iterrows():
        ax.annotate(f"{e.time:%Y} M{e.mag:.1f}", (e.lon, e.lat), xytext=(5, 4),
                    textcoords="offset points", fontsize=7.5)
    ax.plot([], [], "s", mfc="none", mec="#c0392b", label="Active cell (M ≥ 4 before 2020)")
    ax.set_xlim(CA_REGION["lon_min"], CA_REGION["lon_max"])
    ax.set_ylim(CA_REGION["lat_min"], CA_REGION["lat_max"])
    ax.set_xticks(np.arange(-125, -113, 1))
    ax.set_yticks(np.arange(32, 43, 1))
    ax.grid(alpha=0.2)
    ax.set_aspect(1 / np.cos(np.radians(37)))
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°N)")
    n_cells = table.cell.nunique()
    ax.set_title(f"California (ANSS ComCat): M ≥ {mc:.1f}, 2005–{d.time.dt.year.max()} "
                 f"({len(d):,} events)\n{n_cells} active 1°×1° cells")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="Depth (km, clipped at 30)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results: pd.DataFrame, path):
    r = results[(results.period == "test") & results.params.isin(["turkey_frozen", "etas"])]
    models = MODELS[1:] + ["ETAS"]
    regions = ["Turkey", "California"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    x = np.arange(len(regions))
    w = 0.26
    for ax, target, title in zip(axes, ["raw", "mainshock"],
                                 ["Raw target (all M ≥ 4)",
                                  "Mainshock target (Gardner-Knopoff)"]):
        for k, model in enumerate(models):
            vals = [r[(r.region == g) & (r.target == target) & (r.model == model)].bss.iloc[0]
                    for g in regions]
            bars = ax.bar(x + (k - 1) * w, vals, w * 0.95, color=COLORS[model], label=model)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.axhline(0, color="k", lw=0.8)
        rates = [r[(r.region == g) & (r.target == target)].event_rate.iloc[0] for g in regions]
        ax.set_xticks(x, [f"{g}\n(event rate {e:.1%})" for g, e in zip(regions, rates)])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test Brier skill score vs climatology")
    axes[0].set_ylim(top=max(axes[0].get_ylim()[1], 0.1) * 1.12)
    axes[1].legend(fontsize=9, loc="upper right")
    fig.suptitle("Same recipe, two regions: test period 2020–2026, frozen Turkey "
                 "hyperparameters (ETAS: 10_etas.py refit per region)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_year(yearly: pd.DataFrame, path):
    yearly = yearly.assign(year=yearly.year.astype(int))
    years = sorted(yearly.year.unique())
    x = np.arange(len(years))
    w = 0.36
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for ax, target, title in zip(axes[:2], ["raw", "mainshock"],
                                 ["Raw target (all M ≥ 4)", "Mainshock target"]):
        for k, model in enumerate(MODELS[1:]):
            d = yearly[(yearly.target == target) & (yearly.model == model)].set_index("year")
            bars = ax.bar(x + (k - 0.5) * w, d.bss.reindex(years), w * 0.95,
                          color=COLORS[model], label=model)
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("BSS vs climatology")
        ax.set_title(f"California test BSS by year: {title}")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    d = yearly[(yearly.target == "raw") & (yearly.model == "Logistic regression")].set_index("year")
    bars = axes[2].bar(x, d.n_pos.reindex(years), 0.6, color="#8fb3de")
    axes[2].bar_label(bars, labels=[f"{n}\n({s:.0%} of LR gain)" for n, s in
                                    zip(d.n_pos.reindex(years), d.gain_share.reindex(years))],
                      fontsize=7, padding=2)
    axes[2].set_ylim(0, d.n_pos.max() * 1.35)
    axes[2].set_ylabel("Positive cell-weeks")
    axes[2].set_title("Positive cell-weeks per year (label: share of the LR Brier-score gain)")
    axes[2].set_xticks(x, [str(y) for y in years])
    axes[2].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def previous_etas_rows():
    path = RESULTS_DIR / "california_results.csv"
    if not path.exists():
        print("No previous ETAS results; run with --etas to add them")
        return []
    old = pd.read_csv(path)
    old = old[(old.region == "California") & (old.params == "etas")]
    print(f"ETAS rows reused from {path.name} ({len(old)} rows; rerun with --etas to refit)")
    return old.to_dict("records")


def main(with_etas: bool):
    t_start = time.time()
    download()
    cat = clean_catalog()
    print(f"Catalog: {len(cat):,} events M >= {CA_MIN_MAG}, {cat.time.min():%Y-%m-%d} – "
          f"{cat.time.max():%Y-%m-%d}")
    print("Magnitude types (all events): "
          + cat.mag_type.value_counts(normalize=True).head(8).round(3).to_dict().__repr__())

    mc, _ = choose_mc(cat)
    summary = catalog_summary(cat, mc)
    summary.to_csv(RESULTS_DIR / "california_catalog_summary.csv", index=False)
    print("\n" + summary.round(3).to_string(index=False))

    dec, table = build_ca_table(cat, mc)
    dec.to_parquet(CATALOG_PATH)
    table.to_parquet(TABLE_PATH)
    n_cells = table.cell.nunique()
    train, valid, test = time_split(table)
    print(f"\nTable: {len(table):,} rows, {n_cells} active cells, {table.week.nunique()} weeks; "
          f"positive rate y {table.y.mean():.2%}, y_main {table.y_main.mean():.2%}")
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        print(f"  {name}: {len(part):,} rows, y {part.y.mean():.2%}, y_main {part.y_main.mean():.2%}")

    with open(RESULTS_DIR / "selected_params.json") as f:
        frozen = json.load(f)
    assert frozen["Logistic regression"]["C"] == LR_C
    rows, fc_test = score_all(table, frozen, "turkey_frozen", n_cells)
    yearly = yearly_scores(test, fc_test, n_cells)
    test_sequences(dec, test, fc_test)

    reselected = reselect(table)
    rows_re, _ = score_all(table, reselected, "reselected", n_cells)
    for r in rows_re:
        r["params_json"] = json.dumps(reselected.get(r["model"], {}))

    print("\nETAS (10_etas.py on the California catalog):")
    rows_etas = run_etas(cat, table, mc, n_cells) if with_etas else previous_etas_rows()

    results = pd.DataFrame(turkey_rows() + turkey_etas_rows() + rows + rows_re + rows_etas
                           + yearly)
    cols = ["region", "params", "period", "year", "target", "model", "bss", "roc_auc",
            "pr_auc", "event_rate", "n_rows", "n_cells", "n_pos", "gain_share", "params_json"]
    results = results.reindex(columns=cols)
    results.to_csv(RESULTS_DIR / "california_results.csv", index=False)
    main_rows = results[results.period.isin(["validation", "test"])]
    print("\n" + main_rows.drop(columns=["year", "gain_share", "params_json"])
          .round(4).to_string(index=False))
    yr = results[results.period == "test_year"]
    print("\nYearly test BSS (frozen):\n"
          + yr.pivot_table(index="year", columns=["target", "model"], values="bss")
          .round(3).to_string())
    print("\n" + results[results.period.str.startswith("test_excl")]
          [["period", "target", "model", "bss", "roc_auc", "n_pos", "gain_share"]]
          .round(4).to_string(index=False))
    print(yr[(yr.target == "raw") & (yr.model == "Logistic regression")]
          [["year", "n_pos", "event_rate", "gain_share"]].round(3).to_string(index=False))

    plot_map(cat, table, mc, FIGURES_DIR / "21_california_map.png")
    plot_comparison(results, FIGURES_DIR / "21_turkey_vs_california.png")
    plot_by_year(yr, FIGURES_DIR / "21_california_bss_by_year.png")
    print(f"\nDone in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    else:
        main(with_etas="--etas" in sys.argv[1:])
