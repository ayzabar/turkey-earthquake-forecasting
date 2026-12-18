"""Step 27: Replication with the AFAD catalog (Turkey's national agency).

Question: are the three Turkey results
  (1) the models beat climatology, thanks to clustering (aftershocks),
  (2) logistic regression ~ gradient boosting ~ ETAS,
  (3) no skill for mainshocks (Gardner-Knopoff declustered target),
a property of the seismicity, or of the EMSC catalog and its labels? The same frozen recipe
is run on the AFAD catalog, on the SAME 136 cells and weeks as the EMSC table, and the
forecasts of each catalog are also scored against the labels of the other one.

Steps (existing modules are reused, their files are NOT modified):
  1. Cleaning: data/raw/afad/afad_catalog.csv (exported from the web interface
     deprem.afad.gov.tr/event-catalog in 54 half-year blocks, 2000-01-01 .. 2026-12-18 UTC,
     35-43N 25-45E, M >= 3.0, all event types, no country filter; not redistributed here,
     and the script skips itself if the file is missing). Explosions ("Patlama") and collapses ("Cokme") are
     dropped; earthquakes ("Deprem") and unknown events ("Bilinmeyen", almost all from the
     2011-2012 Van sequence) are kept. AFAD's preferred `magnitude` is used as given
     (Md until ~2010, Ml 2007-2013, ML + Mw from 2014). Same schema and region rule as
     catalog_clean.parquet (02_clean_eda.clean: lat in [35, 43), lon in [25, 45), 0.1 bins).
  2. Catalog comparison with EMSC (catalog_clean.parquet), 2000-01-01 .. DOWNLOAD_END:
     yearly counts M >= 3.2 and M >= 4, yearly MAXC Mc (02_clean_eda.mc_maxc) and Aki
     b-values. The AFAD export starts at M 3.0, so MAXC + 0.2 can never be below 3.2:
     MAXC alone cannot show that AFAD is complete at 3.2. Mc rule (fixed before any model
     was fitted on AFAD): the larger of (a) the largest yearly MAXC Mc over the years whose
     events enter the features (2004 onwards: the longest window is 365 days before the
     first training week) and (b) the b-value stability Mc of 20_california.b_stable_mc on
     the pooled 2005+ AFAD catalog.
     Event matching AFAD <-> EMSC: candidate pairs within 30 s and 50 km; greedy
     ONE-TO-ONE assignment in increasing order of |dt| / 30 s + distance / 50 km. Reported
     by era and by AFAD magnitude type: match rate, median magnitude difference AFAD - EMSC
     (all pairs, and pairs with mean magnitude >= 3.8, a symmetric selection that is not
     biased by the M 3.0 export floor), and the decomposition of EMSC M >= 4 events into
     "AFAD also M >= 4", "AFAD below 4 (magnitude offset)" and "not in AFAD (missing)".
  3. Cell x week table with 03_build_table.build_table on the AFAD catalog, with the
     active cells of data/processed/table.parquet and end = DOWNLOAD_END, so that keys
     (cell, week) equal the EMSC table. Gardner-Knopoff mainshock target y_main
     (09_declustered.decluster_catalog / weekly_target; declustered catalog only defines
     the target, features always come from the raw catalog).
  4. Target agreement y_afad vs y_emsc (and y_main) per split and per year: positives,
     both, only-AFAD, only-EMSC, agreement, Cohen's kappa.
  5. Replication: climatology, LR (C = 0.1), GB (results/selected_params.json), frozen.
     Validation: fit train (2005-2015), score valid (2016-2019); test: fit train + valid,
     score test (2020+), once. BSS vs the AFAD climatology of the same target, 4-week block
     bootstrap 95% intervals (metrics_extra.block_bootstrap, 1000 resamples, config.SEED)
     and paired differences (LR - GB, LR - ETAS, ...). Sensitivities: training rows from
     2010-01-04 only (both catalogs), the test period without 2023, and AFAD features
     counted with M >= 3.5 instead of the selected Mc (targets unchanged).
     EMSC rows are recomputed from the existing prediction files
     data/processed/pred_baselines.parquet (11_evaluation_extended.py) and
     pred_etas.parquet (10_etas.py) with the same bootstrap, and checked against
     results/bootstrap_ci.csv, results/test_results.csv, results/declustered_results.csv
     and results/etas_results.csv.
  6. Cross-catalog: EMSC-model forecasts (test_predictions.parquet / pred_baselines.parquet
     / pred_etas.parquet) scored against AFAD targets (reference: AFAD climatology), and
     AFAD-model forecasts scored against EMSC targets (reference: EMSC climatology).
  7. ETAS: 10_etas.run_fit / forecast with the module globals REGION and FEATURE_MC set
     temporarily (try/finally), fit 2005-2015 -> validation, 2005-2019 -> test. Only with
     --etas; the forecasts are saved to data/processed/afad_pred_etas.parquet and reused
     by later runs without the flag (ETAS rows are skipped if the file does not exist).

Inputs:  data/raw/afad/afad_catalog.csv, data/processed/catalog_clean.parquet,
         data/processed/catalog_declustered.parquet, data/processed/table.parquet,
         data/processed/test_predictions.parquet, data/processed/pred_baselines.parquet,
         data/processed/pred_etas.parquet, results/selected_params.json,
         results/bootstrap_ci.csv, results/test_results.csv,
         results/declustered_results.csv, results/etas_results.csv (checks only)
Outputs: data/processed/afad_catalog.parquet, data/processed/afad_table.parquet (+ y_main),
         data/processed/afad_pred_etas.parquet (with --etas)
         results/afad_catalog_comparison.csv   yearly AFAD vs EMSC counts, Mc, b, matching
         results/afad_b_value_vs_mc.csv        b-value vs Mc by era and catalog
         results/afad_magnitude_offsets.csv    matching and AFAD - EMSC magnitude by group
         results/afad_target_agreement.csv     y_afad vs y_emsc per split and year
         results/afad_results.csv              all BSS rows with 95% intervals
         results/figures/28_afad_yearly_counts.png, 28_afad_magnitude_offset.png,
         results/figures/28_afad_test_bss.png

Run from src/:  ../.venv/bin/python 27_afad_replication.py          (~1 min, ETAS reused)
                ../.venv/bin/python 27_afad_replication.py --etas   (~1.7 min, + ETAS fits)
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

from config import (DOWNLOAD_END, FEATURE_MC, FIGURES_DIR, HISTORY_START, PROCESSED_DIR,
                    RAW_DIR, REGION, RESULTS_DIR, SEED, TARGET_MAG, TEST_START, TRAIN_START)
from declustering import haversine_km
from evaluation import time_split
from metrics_extra import block_bootstrap, extended_metrics, model_pairs, summarise_bootstrap


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ca = load_module("california", "20_california.py")   # b_stable_mc and the loaded modules
eda, bt, dc = ca.eda, ca.bt, ca.dc                     # 02_clean_eda, 03_build_table, 09

EPS = 1e-9
AFAD_RAW = RAW_DIR / "afad" / "afad_catalog.csv"
CATALOG_PATH = PROCESSED_DIR / "afad_catalog.parquet"
TABLE_PATH = PROCESSED_DIR / "afad_table.parquet"
ETAS_PRED_PATH = PROCESSED_DIR / "afad_pred_etas.parquet"
CLEAN_COLS = ["event_id", "time", "lat", "lon", "depth", "mag", "mag_type"]
# AFAD event types -> English labels ("\u00c7\u00f6kme" = "Cokme" with c-cedilla)
EVENT_TYPES = {"Deprem": "earthquake", "Bilinmeyen": "unknown", "Patlama": "explosion",
               "\u00c7\u00f6kme": "collapse"}
DROP_TYPES = {"explosion", "collapse"}
COMPARE_START = HISTORY_START                         # 2000-01-01
ERAS = [("2000-2009", 2000, 2010), ("2010-2013", 2010, 2014), ("2014-2019", 2014, 2020),
        ("2020+", 2020, 2100)]
MATCH_DT_S, MATCH_KM = 30.0, 50.0
LON_BANDS = {"west 25-29E": (25.0, 29.0), "central 29-40E": (29.0, 40.0),
             "east 40-45E": (40.0, 45.0)}
SYM_MIN_MAG = 3.8          # pairs with (AFAD + EMSC) / 2 >= 3.8 for the unbiased offset
SENS_TRAIN_START = "2010-01-04"
MC_SENS = 3.5              # sensitivity: AFAD feature counts with M >= 3.5
BLOCK_WEEKS, N_BOOT = 4, 1000
LR_C = 0.1
REF = "Climatology"
MODELS = ["Logistic regression", "Gradient boosting", "ETAS"]
COLORS = {"Climatology": "#999999", "Logistic regression": "#4C72B0",
          "Gradient boosting": "#DD8452", "ETAS": "#55A868"}
HATCH = {"Logistic regression": "", "Gradient boosting": "", "ETAS": "//"}


class feature_mc_globals:
    """Temporarily sets FEATURE_MC in the reused modules (no-op if mc == FEATURE_MC)."""

    def __init__(self, mc):
        self.mc = mc

    def __enter__(self):
        self.saved = [(m, m.FEATURE_MC) for m in (bt, dc, dc.build_table_mod)]
        for m, _ in self.saved:
            m.FEATURE_MC = self.mc

    def __exit__(self, *exc):
        for m, v in self.saved:
            m.FEATURE_MC = v


def era_of(years) -> np.ndarray:
    years = np.asarray(years)
    out = np.full(len(years), "", dtype=object)
    for name, y0, y1 in ERAS:
        out[(years >= y0) & (years < y1)] = name
    return out


# ---------------------------------------------------------------- 1. cleaning
def clean_afad(raw: pd.DataFrame):
    """AFAD export -> catalog_clean schema (+ event_type). Returns (catalog, counts)."""
    unknown = set(raw.eventType.unique()) - set(EVENT_TYPES)
    if unknown:
        raise ValueError(f"unmapped AFAD event types: {sorted(map(ascii, unknown))}")
    df = raw.assign(event_type=raw.eventType.map(EVENT_TYPES))
    counts = {"raw": len(df), **{f"type_{k}": int(v) for k, v in
                                 df.event_type.value_counts().sort_index().items()}}
    df = df[~df.event_type.isin(DROP_TYPES)]
    counts["after_type_filter"] = len(df)
    out = pd.DataFrame({
        "event_id": df["id"].astype(str).astype("string"),
        "time": pd.to_datetime(df.eventDate, format="ISO8601").dt.tz_localize(None)
        .astype("datetime64[us]"),
        "lat": df.latitude.astype(float), "lon": df.longitude.astype(float),
        "depth": df.depth.astype(float),
        "mag": (df.magnitude.astype(float) / eda.BIN).round() * eda.BIN,
        "mag_type": df.magnitudeType.astype("string"),
        "event_type": df.event_type.astype("string")})
    out = out.dropna(subset=["time", "lat", "lon", "mag"])
    out = out[(out.lat >= REGION["lat_min"]) & (out.lat < REGION["lat_max"])
              & (out.lon >= REGION["lon_min"]) & (out.lon < REGION["lon_max"])]
    counts["after_region"] = len(out)
    assert out.event_id.is_unique
    out = out.sort_values(["time", "event_id"], kind="stable").reset_index(drop=True)
    return out, counts


# ---------------------------------------------------------------- 2. comparison
def match_events(a: pd.DataFrame, b: pd.DataFrame, max_dt_s=MATCH_DT_S, max_km=MATCH_KM):
    """One-to-one matching of catalog a to catalog b (columns time, lat, lon).
    Candidate pairs: |dt| <= max_dt_s and epicentral distance <= max_km. Pairs are taken
    in increasing order of |dt| / max_dt_s + distance / max_km (ties: a position, then b
    position); an event of either catalog is used at most once.
    Returns (match, dt_s, dist_km, n_candidates): for every row of a, the position in b of
    its match (-1 if none), the signed time difference a - b (s), the distance and the
    number of candidate b events within the window."""
    ta = ((a.time - pd.Timestamp(0)) / pd.Timedelta(seconds=1)).to_numpy(float)
    tb = ((b.time - pd.Timestamp(0)) / pd.Timedelta(seconds=1)).to_numpy(float)
    ob = np.argsort(tb, kind="stable")
    tbs = tb[ob]
    lo = np.searchsorted(tbs, ta - max_dt_s, side="left")
    hi = np.searchsorted(tbs, ta + max_dt_s, side="right")
    n = hi - lo
    ia = np.repeat(np.arange(len(a)), n)
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    ib = ob[np.repeat(lo, n) + offs]
    dt = ta[ia] - tb[ib]
    dist = haversine_km(a.lat.to_numpy(float)[ia], a.lon.to_numpy(float)[ia],
                        b.lat.to_numpy(float)[ib], b.lon.to_numpy(float)[ib])
    ok = (np.abs(dt) <= max_dt_s) & (dist <= max_km)
    ia, ib, dt, dist = ia[ok], ib[ok], dt[ok], dist[ok]
    n_cand = np.bincount(ia, minlength=len(a))
    score = np.abs(dt) / max_dt_s + dist / max_km
    match = np.full(len(a), -1, np.int64)
    dt_out = np.full(len(a), np.nan)
    dist_out = np.full(len(a), np.nan)
    used_b = np.zeros(len(b), bool)
    for k in np.lexsort((ib, ia, score)):
        i, j = ia[k], ib[k]
        if match[i] < 0 and not used_b[j]:
            match[i], used_b[j] = j, True
            dt_out[i], dist_out[i] = dt[k], dist[k]
    return match, dt_out, dist_out, n_cand


def matched_pairs(afad: pd.DataFrame, emsc: pd.DataFrame) -> tuple:
    match, dt, dist, n_cand = match_events(afad, emsc)
    a = afad.assign(match=match, dt_s=dt, dist_km=dist, n_candidates=n_cand,
                    year=afad.time.dt.year.to_numpy())
    m = match >= 0
    a["emsc_mag"] = np.nan
    a.loc[m, "emsc_mag"] = emsc.mag.to_numpy()[match[m]]
    a["emsc_mag_type"] = pd.Series(pd.NA, index=a.index, dtype="string")
    a.loc[m, "emsc_mag_type"] = emsc.mag_type.astype("string").to_numpy()[match[m]]
    a["diff"] = a.mag - a.emsc_mag
    a["era"] = era_of(a.year)
    e = emsc.assign(year=emsc.time.dt.year.to_numpy(), afad_mag=np.nan)
    e["era"] = era_of(e.year)
    e.loc[e.index[match[m]], "afad_mag"] = a.mag.to_numpy()[m]
    return a, e


def b_stability_mc(afad: pd.DataFrame):
    """Mc rule of the module docstring. Returns (mc, yearly MAXC Mc, pooled b table)."""
    yearly = eda.yearly_mc(afad)
    first_feature_year = (pd.Timestamp(TRAIN_START) - pd.Timedelta(days=365)).year
    used = yearly[yearly.index >= first_feature_year]
    recent = afad[afad.time >= eda.EDA_START]
    b_table = pd.Series({m: eda.b_value(recent.mag, m)
                         for m in np.arange(3.0, 4.05, 0.1).round(1)}, name="b")
    mc_b = ca.b_stable_mc(b_table)
    mc = round(max(float(used.max()), mc_b), 1)
    print(f"AFAD yearly MAXC Mc {yearly.index.min()}-{yearly.index.max()}: "
          f"{yearly.to_dict()}")
    print(f"  (the export floor is M 3.0, so MAXC + 0.2 >= 3.2 by construction; "
          f"{int((yearly > 3.2).sum())} years above 3.2: "
          f"{yearly[yearly > 3.2].to_dict()})")
    print(f"  max yearly MAXC Mc over feature years ({first_feature_year}+): {used.max()}")
    print("  pooled 2005+ b-value vs Mc: " + b_table.round(3).to_dict().__repr__())
    print(f"  b-stability Mc = {mc_b}; selected AFAD feature Mc = {mc} "
          f"(EMSC FEATURE_MC = {FEATURE_MC})")
    return mc, yearly, b_table


def b_by_era(afad, emsc) -> pd.DataFrame:
    rows = []
    for cat_name, cat in [("AFAD", afad), ("EMSC", emsc)]:
        eras = era_of(cat.time.dt.year.to_numpy())
        groups = [(name, eras == name) for name, _, _ in ERAS]
        groups.append(("2005+", (cat.time >= eda.EDA_START).to_numpy()))
        for name, sel in groups:
            mags = cat.mag[sel]
            for mc in np.arange(3.0, 4.05, 0.1).round(1):
                rows.append({"catalog": cat_name, "era": name, "mc": mc,
                             "n": int((mags >= mc - EPS).sum()),
                             "b_aki": eda.b_value(mags, mc)})
    return pd.DataFrame(rows)


def yearly_comparison(afad, emsc, a_pairs, e_pairs, mc) -> pd.DataFrame:
    types = ["Md", "Ml", "ML", "Mw", "MW"]
    rows = []
    for year in range(int(afad.time.dt.year.min()), int(afad.time.dt.year.max()) + 1):
        a = afad[afad.time.dt.year == year]
        e = emsc[emsc.time.dt.year == year]
        ap = a_pairs[a_pairs.year == year]
        ep = e_pairs[(e_pairs.year == year) & (e_pairs.mag >= TARGET_MAG - EPS)]
        sym = ap[(ap.match >= 0) & ((ap.mag + ap.emsc_mag) / 2 >= SYM_MIN_MAG - EPS)]
        r = {"year": year,
             "n_afad_m3": len(a), "n_afad_mc": int((a.mag >= mc - EPS).sum()),
             "n_emsc_mc": int((e.mag >= mc - EPS).sum()),
             "n_afad_m4": int((a.mag >= TARGET_MAG - EPS).sum()),
             "n_emsc_m4": int((e.mag >= TARGET_MAG - EPS).sum())}
        r["ratio_mc_afad_emsc"] = r["n_afad_mc"] / max(r["n_emsc_mc"], 1)
        r["ratio_m4_afad_emsc"] = r["n_afad_m4"] / max(r["n_emsc_m4"], 1)
        r.update({"mc_maxc_afad": eda.mc_maxc(a.mag), "mc_maxc_emsc": eda.mc_maxc(e.mag),
                  "b_afad_at_mc": eda.b_value(a.mag, mc), "b_emsc_at_mc": eda.b_value(e.mag, mc),
                  "b_afad_at_3.5": eda.b_value(a.mag, 3.5),
                  "b_emsc_at_3.5": eda.b_value(e.mag, 3.5),
                  "afad_dominant_type": a.mag_type.mode().iloc[0],
                  "emsc_dominant_type": e[e.mag >= mc - EPS].mag_type.mode().iloc[0]})
        shares = a.mag_type.value_counts(normalize=True)
        for t in types:
            r[f"afad_share_{t}"] = float(shares.get(t, 0.0))
        r["afad_share_unknown_event_type"] = float((a.event_type == "unknown").mean())
        r["afad_match_rate"] = float((ap.match >= 0).mean())
        r["emsc_m4_matched_share"] = float(ep.afad_mag.notna().mean()) if len(ep) else np.nan
        r["median_diff_afad_minus_emsc_sym"] = float(sym["diff"].median()) if len(sym) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out.insert(1, "feature_mc", mc)
    return out


def offset_rows(a_pairs, e_pairs) -> pd.DataFrame:
    """Matching statistics and AFAD - EMSC magnitude differences by group."""
    def stats(kind, name, a, e):
        m = a[a.match >= 0]
        sym = m[(m.mag + m.emsc_mag) / 2 >= SYM_MIN_MAG - EPS]
        a4 = a[a.mag >= TARGET_MAG - EPS]
        r = {"group_type": kind, "group": name, "n_afad": len(a), "n_matched": len(m),
             "match_rate": len(m) / max(len(a), 1),
             "n_with_candidate": int((a.n_candidates > 0).sum()),
             "median_diff_all": m["diff"].median(), "mean_diff_all": m["diff"].mean(),
             "share_same_mag": float((m["diff"].abs() < 0.05).mean()) if len(m) else np.nan,
             "q25_diff_all": m["diff"].quantile(0.25), "q75_diff_all": m["diff"].quantile(0.75),
             "n_sym": len(sym), "median_diff_sym": sym["diff"].median(),
             "q25_diff_sym": sym["diff"].quantile(0.25),
             "q75_diff_sym": sym["diff"].quantile(0.75),
             "mean_diff_sym": sym["diff"].mean(), "sd_diff_sym": sym["diff"].std(),
             "median_abs_dt_s": m.dt_s.abs().median(), "median_dist_km": m.dist_km.median(),
             "emsc_main_type": m.emsc_mag_type.mode().iloc[0] if len(m) else "",
             "n_afad_m4": len(a4),
             "afad_m4_matched_emsc_m4": int((a4.emsc_mag >= TARGET_MAG - EPS).sum()),
             "afad_m4_matched_emsc_below4": int((a4.emsc_mag < TARGET_MAG - EPS).sum()),
             "afad_m4_unmatched": int(a4.emsc_mag.isna().sum())}
        if e is not None:
            e4 = e[e.mag >= TARGET_MAG - EPS]
            r.update({"n_emsc_m4": len(e4),
                      "emsc_m4_afad_m4": int((e4.afad_mag >= TARGET_MAG - EPS).sum()),
                      "emsc_m4_afad_below4": int((e4.afad_mag < TARGET_MAG - EPS).sum()),
                      "emsc_m4_not_in_afad": int(e4.afad_mag.isna().sum())})
            r["emsc_m4_share_missing"] = r["emsc_m4_not_in_afad"] / max(len(e4), 1)
            r["emsc_m4_share_offset"] = r["emsc_m4_afad_below4"] / max(len(e4), 1)
            miss = e4[e4.afad_mag.isna()]
            r["emsc_m4_missing_share_mb"] = float((miss.mag_type.astype(str).str.lower()
                                                   == "mb").mean()) if len(miss) else np.nan
        return r

    rows = [stats("all", "2000-2026", a_pairs, e_pairs)]
    for name, _, _ in ERAS:
        rows.append(stats("era", name, a_pairs[a_pairs.era == name],
                          e_pairs[e_pairs.era == name]))
    for name, _, _ in ERAS:     # where are the missing events? west / central / east
        for band, (l0, l1) in LON_BANDS.items():
            sa = (a_pairs.era == name) & (a_pairs.lon >= l0) & (a_pairs.lon < l1)
            se = (e_pairs.era == name) & (e_pairs.lon >= l0) & (e_pairs.lon < l1)
            rows.append(stats("era_x_lon_band", f"{name} {band}", a_pairs[sa], e_pairs[se]))
    for t in sorted(a_pairs.mag_type.unique()):
        rows.append(stats("afad_mag_type", t, a_pairs[a_pairs.mag_type == t], None))
    for t in ["unknown"]:
        rows.append(stats("afad_event_type", t, a_pairs[a_pairs.event_type == t], None))
    for (era, t), d in a_pairs.groupby(["era", "mag_type"]):
        if len(d) >= 30:
            rows.append(stats("era_x_afad_mag_type", f"{era} {t}", d, None))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. tables
def build_afad_table(afad: pd.DataFrame, emsc_table: pd.DataFrame, mc: float):
    cells = sorted(emsc_table.cell.unique())
    with feature_mc_globals(mc):
        dec = dc.decluster_catalog(afad)
        table = bt.build_table(afad[CLEAN_COLS], active_cells=cells, end=DOWNLOAD_END)
        big = dec[dec.mag >= TARGET_MAG - EPS]
        assert np.array_equal(dc.weekly_target(big, table), table.y.to_numpy()), \
            "target recomputation does not match the AFAD table"
        table["y_main"] = dc.weekly_target(big[big.is_mainshock.fillna(False).astype(bool)],
                                           table)
    assert (table.y_main <= table.y).all()
    keys = ["cell", "week"]
    assert table[keys].reset_index(drop=True).equals(emsc_table[keys].reset_index(drop=True)), \
        "AFAD table keys differ from table.parquet"
    sub = dec[dec.mag >= mc - EPS]
    s4 = sub[(sub.mag >= TARGET_MAG - EPS) & (sub.time >= TRAIN_START)]
    print(f"AFAD declustering (M >= {mc}): {sub.is_mainshock.mean():.1%} mainshocks; "
          f"M >= 4 since 2005: {int(s4.is_mainshock.sum())} of {len(s4)} "
          f"({s4.is_mainshock.mean():.1%})")
    return table


def emsc_table_with_main():
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    dec = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    big = dec[dec.mag >= TARGET_MAG - EPS]
    assert np.array_equal(dc.weekly_target(big, table), table.y.to_numpy())
    table["y_main"] = dc.weekly_target(big[big.is_mainshock.astype(bool)], table)
    return table


# ---------------------------------------------------------------- 4. agreement
def agreement(ya, ye) -> dict:
    """Agreement of two 0/1 label vectors, with Cohen's kappa."""
    ya, ye = np.asarray(ya, int), np.asarray(ye, int)
    n = len(ya)
    both, only_a, only_e = int(((ya == 1) & (ye == 1)).sum()), int(((ya == 1) & (ye == 0)).sum()), \
        int(((ya == 0) & (ye == 1)).sum())
    po = float((ya == ye).mean())
    pa, pe_ = ya.mean(), ye.mean()
    pexp = pa * pe_ + (1 - pa) * (1 - pe_)
    kappa = (po - pexp) / (1 - pexp) if pexp < 1 else np.nan
    return {"n_rows": n, "pos_afad": int(ya.sum()), "pos_emsc": int(ye.sum()), "pos_both": both,
            "only_afad": only_a, "only_emsc": only_e, "agreement": po, "kappa": float(kappa),
            "jaccard_pos": both / max(both + only_a + only_e, 1)}


def target_agreement(both: pd.DataFrame) -> pd.DataFrame:
    train, valid, test = time_split(both)
    rows = []
    for target, ca_, ce_ in [("raw", "y_afad", "y_emsc"), ("mainshock", "y_main_afad",
                                                           "y_main_emsc")]:
        groups = [("split", "train", train), ("split", "valid", valid), ("split", "test", test),
                  ("split", "all", both)]
        groups += [("year", str(y), d) for y, d in both.groupby(both.week.dt.year)]
        for kind, name, d in groups:
            rows.append({"target": target, "group_type": kind, "group": name,
                         **agreement(d[ca_], d[ce_])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5./6. scoring
def score_forecasts(y, forecasts: dict, weeks, meta: dict) -> list:
    """Point metrics, 4-week block bootstrap 95% intervals of the BSS against forecasts[REF]
    and paired BSS differences (every model - reference, every pair of models)."""
    y = np.asarray(y, float)
    p_ref = np.asarray(forecasts[REF], float)
    point = {m: extended_metrics(y, p, p_ref) for m, p in forecasts.items()}
    boot = block_bootstrap(y, forecasts, REF, weeks, block_weeks=BLOCK_WEEKS, n_boot=N_BOOT,
                           seed=SEED)
    summ = summarise_bootstrap(boot, point, model_pairs(list(forecasts), REF), metrics=["bss"])
    rows = []
    for _, s in summ.iterrows():
        r = {**meta, "model": s["name"], "kind": s.kind, "bss": s.estimate,
             "ci_low": s.ci_low, "ci_high": s.ci_high, "p_le0": s.p_le0}
        if s.kind == "model":
            pm = point[s["name"]]
            r.update({k: pm[k] for k in ["roc_auc", "pr_auc", "ig_per_event_bits",
                                         "mean_forecast", "event_rate", "n_rows"]})
            r["n_pos"] = int(y.sum())
        elif s["name"].endswith(f" - {REF}"):
            continue    # identical to the model's own BSS row
        rows.append(r)
    return rows


def own_forecasts(fit_rows, ev_rows, col, params, etas=None):
    """Climatology, LR and GB of 09_declustered.fit_and_score (+ ETAS forecasts if given)."""
    _, fc, _ = dc.fit_and_score(fit_rows, ev_rows, col, params)
    fc = {REF: fc["Climatology"], "Logistic regression": fc["Logistic regression"],
          "Gradient boosting": fc["Gradient boosting"]}
    if etas is not None:
        fc["ETAS"] = etas
    return fc


def etas_for(pred, period, ev_rows):
    if pred is None:
        return None
    p = pred[pred.period == period]
    m = ev_rows[["week", "cell"]].merge(p, on=["week", "cell"], how="left")
    assert m.p_etas.notna().all()
    return m.p_etas.to_numpy()


def replication(table, catalog, params, etas_pred, n_cells,
                analyses=(("replication", TRAIN_START), ("train_from_2010", SENS_TRAIN_START))):
    """Frozen recipe on one catalog's own table; also the 2010-start sensitivity and the
    test period without 2023. Returns (rows, {(split, target): forecasts})."""
    train, valid, test = time_split(table)
    rows, keep = [], {}
    for analysis, start in analyses:
        tr = train[train.week >= start]
        for split, fit_rows, ev_rows, period in [("validation", tr, valid, "valid"),
                                                 ("test", pd.concat([tr, valid]), test, "test")]:
            etas = etas_for(etas_pred, period, ev_rows) if analysis == "replication" else None
            for target, col in [("raw", "y"), ("mainshock", "y_main")]:
                fc = own_forecasts(fit_rows, ev_rows, col, params, etas)
                meta = {"analysis": analysis, "catalog": catalog, "label_catalog": catalog,
                        "target": target, "split": split, "train_start": start,
                        "n_cells": n_cells}
                rows += score_forecasts(ev_rows[col], fc, ev_rows.week, meta)
                if analysis == "replication":
                    keep[(split, target)] = fc
                    if split == "test":
                        m = (ev_rows.week.dt.year != 2023).to_numpy()
                        rows += score_forecasts(ev_rows[col].to_numpy()[m],
                                                {k: v[m] for k, v in fc.items()},
                                                ev_rows.week[m],
                                                {**meta, "analysis": "test_excl_2023"})
    return rows, keep


def emsc_prediction_forecasts(table):
    """EMSC forecasts from the existing prediction files, aligned to table rows."""
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    etas = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet")
    tp = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    chk = base[base.period == "test"].merge(tp, on=["week", "cell"], suffixes=("", "_tp"))
    assert len(chk) == len(tp)
    for c in ["p_climatology", "p_logistic_regression", "p_gradient_boosting", "y"]:
        assert np.allclose(chk[c], chk[c + "_tp"], rtol=0, atol=1e-12), c
    train, valid, test = time_split(table)
    out = {}
    for split, period, ev in [("validation", "valid", valid), ("test", "test", test)]:
        m = ev[["week", "cell", "y", "y_main"]].merge(
            base[base.period == period], on=["week", "cell"], how="left", suffixes=("", "_b"))
        m = m.merge(etas[etas.period == period][["week", "cell", "p_etas"]],
                    on=["week", "cell"], how="left")
        assert (m.y == m.y_b).all() and (m.y_main == m.y_main_b).all()
        assert m.notna().all().all()
        for target, sfx in [("raw", ""), ("mainshock", "__main")]:
            out[(split, target)] = {REF: m["p_climatology" + sfx].to_numpy(),
                                    "Logistic regression": m["p_logistic_regression" + sfx].to_numpy(),
                                    "Gradient boosting": m["p_gradient_boosting" + sfx].to_numpy(),
                                    "ETAS": m.p_etas.to_numpy()}
    return out


def emsc_rows(table, n_cells):
    fcs = emsc_prediction_forecasts(table)
    train, valid, test = time_split(table)
    rows = []
    for (split, target), fc in fcs.items():
        ev = valid if split == "validation" else test
        col = "y" if target == "raw" else "y_main"
        meta = {"analysis": "emsc_reference", "catalog": "EMSC", "label_catalog": "EMSC",
                "target": target, "split": split, "train_start": TRAIN_START,
                "n_cells": n_cells}
        rows += score_forecasts(ev[col], fc, ev.week, meta)
        if split == "test":
            m = (ev.week.dt.year != 2023).to_numpy()
            rows += score_forecasts(ev[col].to_numpy()[m], {k: v[m] for k, v in fc.items()},
                                    ev.week[m], {**meta, "analysis": "test_excl_2023"})
    check_emsc(pd.DataFrame(rows))
    return rows, fcs


def check_emsc(r: pd.DataFrame):
    """The recomputed EMSC rows must equal the numbers already reported."""
    r = r[r.analysis == "emsc_reference"]
    boot = pd.read_csv(RESULTS_DIR / "bootstrap_ci.csv")
    boot = boot[(boot.block_weeks == BLOCK_WEEKS) & (boot.metric == "bss")]
    n = 0
    for _, row in r.iterrows():
        period = "valid" if row.split == "validation" else "test"
        b = boot[(boot.period == period) & (boot.scenario == row.target)
                 & (boot.name == row.model)]
        if len(b):
            assert np.allclose(b[["estimate", "ci_low", "ci_high"]].to_numpy()[0],
                               [row.bss, row.ci_low, row.ci_high], atol=1e-9), row.model
            n += 1
    test = pd.read_csv(RESULTS_DIR / "test_results.csv", index_col="model")
    dec = pd.read_csv(RESULTS_DIR / "declustered_results.csv")
    et = pd.read_csv(RESULTS_DIR / "etas_results.csv")
    for _, row in r[r.kind == "model"].iterrows():
        if row.model == "ETAS":
            ref = et[(et.period == row.split) & (et.target == row.target) & (et.model == "ETAS")]
        else:
            ref = dec[(dec.period == row.split) & (dec.model == row.model)
                      & (dec.scenario == ("raw" if row.target == "raw" else "declustered"))]
        assert abs(ref.bss.iloc[0] - row.bss) < 1e-9, (row.split, row.target, row.model)
    t = r[(r.split == "test") & (r.target == "raw") & (r.kind == "model")].set_index("model")
    for mdl in ["Climatology", "Logistic regression", "Gradient boosting"]:
        assert abs(test.loc[mdl, "bss"] - t.loc[mdl, "bss"]) < 1e-9
    print(f"EMSC rows reproduce bootstrap_ci.csv ({n} intervals), test_results.csv, "
          "declustered_results.csv and etas_results.csv")


def cross_catalog(afad_table, emsc_table, afad_fc, emsc_fc, n_cells):
    """Forecasts of one catalog scored against the labels of the other; the reference is
    the climatology of the LABEL catalog (fitted on its own labels)."""
    rows = []
    _, va, te = time_split(afad_table)
    _, ve, tee = time_split(emsc_table)
    for split, ev_a, ev_e in [("validation", va, ve), ("test", te, tee)]:
        for target, col in [("raw", "y"), ("mainshock", "y_main")]:
            for src, dst, src_fc, dst_fc, ev in [("EMSC", "AFAD", emsc_fc, afad_fc, ev_a),
                                                 ("AFAD", "EMSC", afad_fc, emsc_fc, ev_e)]:
                s, d = src_fc[(split, target)], dst_fc[(split, target)]
                fc = {REF: d[REF], f"Climatology ({src})": s[REF]}
                fc.update({m: s[m] for m in MODELS if m in s})
                meta = {"analysis": "cross_catalog", "catalog": src, "label_catalog": dst,
                        "target": target, "split": split, "train_start": TRAIN_START,
                        "n_cells": n_cells}
                rows += score_forecasts(ev[col], fc, ev.week, meta)
    return rows


# ---------------------------------------------------------------- 7. ETAS
def run_etas(afad, table, mc):
    """10_etas.py fits and forecasts on the AFAD catalog (globals set temporarily)."""
    et = load_module("etas_script", "10_etas.py")
    saved = (et.REGION, et.FEATURE_MC)
    et.REGION, et.FEATURE_MC = REGION, mc
    preds = []
    try:
        cat = afad[afad.time < DOWNLOAD_END]
        cat_mc = cat[cat.mag >= mc - EPS][CLEAN_COLS].reset_index(drop=True)
        cat_e = cat_mc[cat_mc.time >= HISTORY_START].reset_index(drop=True)
        train, valid, test = time_split(table)
        for name, t1, t2, period in et.FITS:
            t0 = time.time()
            summary, par, b, bg = et.run_fit(name, t1, t2, cat_mc, cat_e)
            ev = valid if period == "valid" else test
            n_mc, p, p_bg = et.forecast(ev, par, b, bg, cat_e)
            preds.append(ev[["week", "cell"]].assign(period=period, p_etas=p,
                                                     p_etas_background=p_bg,
                                                     n_expected_mc=n_mc))
            print(f"  ETAS {name}: b = {b:.3f}, branching ratio "
                  f"{summary['branching_ratio']:.3f}, mean forecast {p.mean():.4f} vs event "
                  f"rate {ev.y.mean():.4f}; {time.time() - t0:.0f} s", flush=True)
    finally:
        et.REGION, et.FEATURE_MC = saved
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(ETAS_PRED_PATH, index=False)
    return pred


# ---------------------------------------------------------------- 8. figures
def shade_eras(ax):
    for (name, y0, y1), c in zip(ERAS, ["#f2f2f2", "#ffffff", "#f2f2f2", "#ffffff"]):
        ax.axvspan(y0 - 0.5, min(y1, 2027) - 0.5, color=c, zorder=0)


def plot_counts(comp, path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.7]})
    era_types = {"2000-2009": "AFAD: Md", "2010-2013": "AFAD: Md -> Ml",
                 "2014-2019": "AFAD: ML + Mw", "2020+": "AFAD: ML + Mw"}
    mc_label = f"M >= {comp.feature_mc.iloc[0]:.1f}"
    for ax, (ca_, ce_, label) in zip(axes[:2], [("n_afad_m4", "n_emsc_m4", "M >= 4.0"),
                                                ("n_afad_mc", "n_emsc_mc", mc_label)]):
        shade_eras(ax)
        ax.plot(comp.year, comp[ce_], "o-", color="#4C72B0", lw=2, ms=5, label="EMSC")
        ax.plot(comp.year, comp[ca_], "s--", color="#C44E52", lw=2, ms=5, label="AFAD")
        ax.set_ylabel(f"Events per year, {label}")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both", axis="y")
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"Yearly number of events with {label} in 35-43N, 25-45E")
    ax = axes[2]
    shade_eras(ax)
    ax.plot(comp.year, comp.ratio_m4_afad_emsc, "s-", color="#C44E52", lw=2, ms=5,
            label="M >= 4.0")
    ax.plot(comp.year, comp.ratio_mc_afad_emsc, "^:", color="#8C564B", lw=1.5, ms=5,
            label=mc_label)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_ylim(0, 1.45)
    ax.set_ylabel("AFAD / EMSC count")
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    for name, y0, y1 in ERAS:
        ax.text((y0 + min(y1, 2027) - 1) / 2, 1.42, era_types[name], ha="center", va="top",
                fontsize=8, color="#444")
    ax.set_xlabel("Year (2026: until 17 December). Shading: AFAD magnitude-type eras")
    ax.set_xticks(range(2000, 2027, 2))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_offsets(off, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    era = off[off.group_type == "era"]
    typ = off[(off.group_type == "afad_mag_type") & (off.n_sym >= 20)]
    d = pd.concat([era, typ])
    labels = list(era.group) + [f"AFAD {t}" for t in typ.group]
    x = np.arange(len(d))
    for xi, (_, r) in zip(x, d.iterrows()):
        c = "#4C72B0" if r.group_type == "era" else "#8172B3"
        ax.vlines(xi, r.q25_diff_sym, r.q75_diff_sym, color="#BBBBBB", lw=7, zorder=1)
        half = 1.96 * r.sd_diff_sym / np.sqrt(r.n_sym)
        ax.errorbar(xi, r.mean_diff_sym, yerr=half, fmt="o", color=c, ms=7, capsize=4,
                    lw=1.5, zorder=2)
        ax.text(xi, -0.43, f"{r.mean_diff_sym:+.2f}\nn={int(r.n_sym)}\nsame {r.share_same_mag:.0%}",
                ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(len(era) - 0.5, color="#999", lw=0.8, ls=":")
    ax.set_ylim(-0.45, 0.25)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("AFAD - EMSC magnitude")
    ax.set_title(f"AFAD - EMSC magnitude of events matched within {MATCH_DT_S:.0f} s and "
                 f"{MATCH_KM:.0f} km\nmean with 95% CI (grey bar: IQR), pairs with mean "
                 f"magnitude >= {SYM_MIN_MAG}\n'same' = share of all matched pairs with equal "
                 f"magnitude", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    y = np.arange(len(era))[::-1]
    parts = [("emsc_m4_afad_m4", "AFAD also M >= 4", "#4C72B0", ""),
             ("emsc_m4_afad_below4", "in AFAD, but M < 4 (offset)", "#DD8452", "//"),
             ("emsc_m4_not_in_afad", "not in AFAD export (missing)", "#BBBBBB", "")]
    left = np.zeros(len(era))
    for col, lab, c, h in parts:
        share = era[col].to_numpy() / era.n_emsc_m4.to_numpy()
        ax.barh(y, share, left=left, color=c, edgecolor="white", lw=2, label=lab, hatch=h)
        for yi, l0, sh in zip(y, left, share):
            if sh > 0.05:
                ax.text(l0 + sh / 2, yi, f"{sh:.0%}", ha="center", va="center", fontsize=8.5)
        left += share
    ax.set_yticks(y, [f"{g}\n(n = {int(n)})" for g, n in zip(era.group, era.n_emsc_m4)])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of EMSC M >= 4 events")
    ax.set_title("Where do the EMSC M >= 4 events go in AFAD?", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bss(res, path):
    groups = [("emsc_reference", "EMSC", "EMSC", "EMSC\n(own labels)"),
              ("replication", "AFAD", "AFAD", "AFAD\n(own labels)"),
              ("train_from_2010", "AFAD", "AFAD", "AFAD,\ntrain 2010-2015"),
              ("cross_catalog", "EMSC", "AFAD", "EMSC forecasts,\nAFAD labels"),
              ("cross_catalog", "AFAD", "EMSC", "AFAD forecasts,\nEMSC labels")]
    r = res[(res.split == "test") & (res.kind == "model")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    w = 0.26
    x = np.arange(len(groups))
    for ax, target, title in zip(axes, ["raw", "mainshock"],
                                 ["Raw target (all M >= 4)",
                                  "Mainshock target (Gardner-Knopoff)"]):
        for k, model in enumerate(MODELS):
            vals, lo, hi = [], [], []
            for analysis, cat, lab, _ in groups:
                s = r[(r.analysis == analysis) & (r.catalog == cat) & (r.label_catalog == lab)
                      & (r.target == target) & (r.model == model)]
                vals.append(s.bss.iloc[0] if len(s) else np.nan)
                lo.append(s.ci_low.iloc[0] if len(s) else np.nan)
                hi.append(s.ci_high.iloc[0] if len(s) else np.nan)
            vals, lo, hi = map(np.array, (vals, lo, hi))
            xs = x + (k - 1) * w
            ax.bar(xs, vals, w * 0.92, color=COLORS[model], hatch=HATCH[model],
                   edgecolor="white", label=model)
            ax.errorbar(xs, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="k",
                        capsize=2.5, lw=1)
            span = 0.012 if target == "raw" else 0.004
            for xi, v, l_, h in zip(xs, vals, lo, hi):
                if np.isfinite(v):
                    up = v >= 0
                    ax.text(xi, (h + span * 0.2) if up else (l_ - span * 0.2), f"{v:.3f}",
                            ha="center", va="bottom" if up else "top", fontsize=6.5,
                            rotation=90)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [g[3] for g in groups], fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test BSS vs climatology of the label catalog\n(95% block-bootstrap CI)")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.15)
    lo_, hi_ = axes[1].get_ylim()
    axes[1].set_ylim(lo_ - 0.03, hi_ + 0.02)
    axes[0].legend(fontsize=9, loc="upper right")
    fig.suptitle("AFAD vs EMSC catalog: test period 2020-2026, frozen recipe "
                 "(no ETAS for the 2010-start sensitivity)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(with_etas: bool):
    t_start = time.time()
    if not AFAD_RAW.exists():
        print(f"{AFAD_RAW} not found: the AFAD export is not redistributed with the code "
              "(see the README); step 27 is skipped.")
        return
    raw = pd.read_csv(AFAD_RAW)
    afad, counts = clean_afad(raw)
    print("AFAD cleaning: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    afad.to_parquet(CATALOG_PATH, index=False)
    print("AFAD magnitude types: " + afad.mag_type.value_counts().to_dict().__repr__())

    # 2. comparison (common period 2000-01-01 .. DOWNLOAD_END)
    emsc = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    emsc = emsc[(emsc.time >= COMPARE_START) & (emsc.time < DOWNLOAD_END)].reset_index(drop=True)
    afad_c = afad[(afad.time >= COMPARE_START) & (afad.time < DOWNLOAD_END)].reset_index(drop=True)
    mc, _, _ = b_stability_mc(afad_c)
    b_by_era(afad_c, emsc).to_csv(RESULTS_DIR / "afad_b_value_vs_mc.csv", index=False)
    t0 = time.time()
    a_pairs, e_pairs = matched_pairs(afad_c, emsc)
    print(f"Matching: {(a_pairs.match >= 0).mean():.1%} of {len(a_pairs):,} AFAD events "
          f"matched one-to-one ({time.time() - t0:.0f} s); "
          f"{(a_pairs.n_candidates > 1).mean():.1%} had more than one candidate")
    comp = yearly_comparison(afad_c, emsc, a_pairs, e_pairs, mc)
    comp.to_csv(RESULTS_DIR / "afad_catalog_comparison.csv", index=False)
    off = offset_rows(a_pairs, e_pairs)
    off.to_csv(RESULTS_DIR / "afad_magnitude_offsets.csv", index=False)
    print("\n" + comp[["year", "n_afad_mc", "n_emsc_mc", "n_afad_m4", "n_emsc_m4",
                       "ratio_m4_afad_emsc", "mc_maxc_afad", "b_afad_at_mc", "b_emsc_at_mc",
                       "afad_dominant_type", "afad_match_rate", "emsc_m4_matched_share",
                       "median_diff_afad_minus_emsc_sym"]].round(3).to_string(index=False))
    print("\n" + off[off.group_type.isin(["all", "era", "afad_mag_type", "afad_event_type",
                                          "era_x_lon_band"])]
          [["group", "n_afad", "match_rate", "share_same_mag", "mean_diff_all", "n_sym",
            "median_diff_sym", "mean_diff_sym", "n_emsc_m4", "emsc_m4_afad_m4",
            "emsc_m4_afad_below4", "emsc_m4_not_in_afad", "emsc_m4_missing_share_mb"]]
          .round(3).to_string(index=False))

    # 3. tables
    emsc_table = emsc_table_with_main()
    afad_table = build_afad_table(afad, emsc_table, mc)
    afad_table.to_parquet(TABLE_PATH, index=False)
    n_cells = afad_table.cell.nunique()
    for name, t in [("AFAD", afad_table), ("EMSC", emsc_table)]:
        tr, va, te = time_split(t)
        print(f"{name} table: {len(t):,} rows, {n_cells} cells; positive rate y train "
              f"{tr.y.mean():.2%} valid {va.y.mean():.2%} test {te.y.mean():.2%}; y_main "
              f"train {tr.y_main.mean():.2%} valid {va.y_main.mean():.2%} "
              f"test {te.y_main.mean():.2%}")

    # 4. agreement
    both = afad_table[["week", "cell", "y", "y_main"]].rename(
        columns={"y": "y_afad", "y_main": "y_main_afad"}).assign(
        y_emsc=emsc_table.y.to_numpy(), y_main_emsc=emsc_table.y_main.to_numpy())
    agr = target_agreement(both)
    agr.to_csv(RESULTS_DIR / "afad_target_agreement.csv", index=False)
    print("\n" + agr[agr.group_type == "split"].round(3).to_string(index=False))

    # 5.-7. models
    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)
    assert params["Logistic regression"]["C"] == LR_C
    if with_etas:
        print("\nETAS (10_etas.py on the AFAD catalog):")
        t0 = time.time()
        etas_pred = run_etas(afad, afad_table, mc)
        print(f"ETAS total {time.time() - t0:.0f} s")
    elif ETAS_PRED_PATH.exists():
        etas_pred = pd.read_parquet(ETAS_PRED_PATH)
        print(f"\nETAS forecasts reused from {ETAS_PRED_PATH.name} (rerun with --etas to refit)")
    else:
        etas_pred = None
        print("\nNo AFAD ETAS forecasts; run with --etas to add them")
    t0 = time.time()
    rows_afad, afad_fc = replication(afad_table, "AFAD", params, etas_pred, n_cells)
    rows_emsc, emsc_fc = emsc_rows(emsc_table, n_cells)
    rows_emsc_sens, _ = replication(emsc_table, "EMSC", params, None, n_cells,
                                    analyses=(("train_from_2010", SENS_TRAIN_START),))
    rows_cross = cross_catalog(afad_table, emsc_table, afad_fc, emsc_fc, n_cells)
    # Sensitivity: AFAD features with a higher Mc (targets, incl. y_main, unchanged)
    with feature_mc_globals(MC_SENS):
        t_sens = bt.build_table(afad[CLEAN_COLS], active_cells=sorted(emsc_table.cell.unique()),
                                end=DOWNLOAD_END)
    assert t_sens[["cell", "week", "y"]].equals(afad_table[["cell", "week", "y"]])
    t_sens["y_main"] = afad_table.y_main.to_numpy()
    rows_mc, _ = replication(t_sens, "AFAD", params, None, n_cells,
                             analyses=((f"feature_mc_{MC_SENS}", TRAIN_START),))
    print(f"Models and bootstrap: {time.time() - t0:.0f} s")

    res = pd.DataFrame(rows_emsc + rows_afad + rows_emsc_sens + rows_cross + rows_mc)
    res["feature_mc"] = np.where(res.analysis == f"feature_mc_{MC_SENS}", MC_SENS,
                                 np.where(res.catalog == "AFAD", mc, FEATURE_MC))
    res["source"] = np.where(res.analysis.isin(["emsc_reference"])
                             | ((res.analysis == "test_excl_2023") & (res.catalog == "EMSC")),
                             "pred_baselines.parquet + pred_etas.parquet (checked against "
                             "bootstrap_ci.csv, test_results.csv, declustered_results.csv, "
                             "etas_results.csv)", "27_afad_replication.py")
    cols = ["analysis", "catalog", "label_catalog", "target", "split", "train_start",
            "feature_mc", "model",
            "kind", "bss", "ci_low", "ci_high", "p_le0", "roc_auc", "pr_auc",
            "ig_per_event_bits", "mean_forecast", "event_rate", "n_rows", "n_pos", "n_cells",
            "source"]
    res = res.reindex(columns=cols)
    res.to_csv(RESULTS_DIR / "afad_results.csv", index=False)
    show = res[res.kind == "model"].drop(columns=["kind", "p_le0", "source", "n_cells",
                                                  "train_start", "mean_forecast"])
    print("\n" + show.round(4).to_string(index=False))
    print("\nPaired differences:\n" + res[res.kind == "difference"]
          [["analysis", "catalog", "label_catalog", "target", "split", "model", "bss",
            "ci_low", "ci_high", "p_le0"]].round(4).to_string(index=False))

    plot_counts(comp, FIGURES_DIR / "28_afad_yearly_counts.png")
    plot_offsets(off, FIGURES_DIR / "28_afad_magnitude_offset.png")
    plot_bss(res, FIGURES_DIR / "28_afad_test_bss.png")
    print(f"\nDone in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main(with_etas="--etas" in sys.argv[1:])
