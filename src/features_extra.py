"""Extra "precursor" features suggested in the seismology literature.

Purpose: add physically motivated features to the cell × week table and test whether
they help, in particular for MAINSHOCKS (see 12_extended_features.py).

Input : the cleaned catalog (time, lat, lon, depth, mag) and the week starts t.
Output: one row per (week, grid cell) with the columns in EXTRA_FEATURES.

All features of week t use ONLY events in [t - w, t) (strictly before t), computed with
the same day-binning + prefix-sum logic as 03_build_table.py: an event on day d is
counted in day bin d, and a window sum over [a, b) is P[b] - P[a]. Only events with
M >= FEATURE_MC (completeness magnitude 3.2) are used.

Features
--------
b-value (Gutenberg-Richter slope; low b = high differential stress, reported to drop
before large events: Schorlemmer, Wiemer & Wyss 2005, Nature 437):
  b_value      Aki (1965) maximum-likelihood b with Utsu's bin correction,
                   b = log10(e) / (mean(M) - (Mc - dM / 2)),  dM = 0.1,
               from events of the last 365 days in the cell and its 8 neighbours
               (3 × 3 block; one cell alone has too few events). If the block has fewer
               than MIN_B_EVENTS events, b is unreliable: it is replaced by b_long.
  b_missing    1 if b_value was replaced (fewer than MIN_B_EVENTS events), else 0.
  b_long       Long-term b of the same 3 × 3 block over the last 5 years; if that also
               has too few events, the regional b of the whole grid from HISTORY_START
               up to t.
  delta_b      b_value - b_long (0 when b_missing): the change of b relative to the
               block's long-term value.

Benioff strain (accelerating moment release, AMR: Bufe & Varnes 1993, JGR 98(B6)):
  Benioff strain of one event = sqrt(E), log10 E [J] = 1.5 M + 4.8.
  benioff30_log, benioff365_log   log10( sum sqrt(E_i) ) over the cell's events in the
                                  last 30 / 365 days (0 if there are none).
  benioff_accel                   (B30 / 30) / (B365 / 365): Benioff strain rate of the
                                  last 30 days relative to the last year (> 1 =
                                  accelerating; 0 if no event in the last year).

Seismic quiescence / rate change (Wyss & Habermann 1988, PAGEOPH 126):
  log_rate_ratio90   log( (n90 + 1) / (e90 + 1) ),  n90 = events in [t - 90, t),
                     e90 = expected 90-day count from the background window
                     [t - 5 years, t - 90 days). < 0 = quiescence, > 0 = activation.
                     (A log rate ratio instead of the Z-value: same sign and meaning,
                     but not dominated by large aftershock bursts.)

Others:
  mean_depth365   mean hypocentral depth (km) of the cell's events in the last 365 days;
                  if there are none, the regional mean depth up to t.
  mmax_5y         largest magnitude in the cell in the last 5 years (0 if none).
  mean_mag365     mean magnitude of the cell's events in the last 365 days (0 if none).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from config import DOWNLOAD_END, FEATURE_MC, HISTORY_START

_spec = importlib.util.spec_from_file_location("build_table",
                                               Path(__file__).with_name("03_build_table.py"))
build_table_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_table_mod)

EXTRA_FEATURES = ["b_value", "b_missing", "b_long", "delta_b", "benioff30_log",
                  "benioff365_log", "benioff_accel", "log_rate_ratio90", "mean_depth365",
                  "mmax_5y", "mean_mag365"]

MAG_BIN = 0.1          # catalog magnitudes are given in 0.1 steps
MIN_B_EVENTS = 30      # minimum number of events for a b-value estimate
B_WINDOW = 365         # days, short-term b
LONG_WINDOW = 1825     # days (5 years): long-term b, background rate, mmax_5y
EPS = 1e-9


def aki_b_value(mean_mag, mc=FEATURE_MC, dm=MAG_BIN):
    """Aki (1965) maximum-likelihood b-value with Utsu's correction for binned
    magnitudes: b = log10(e) / (mean(M) - (Mc - dM/2))."""
    return np.log10(np.e) / (np.asarray(mean_mag, float) - (mc - dm / 2))


def benioff_sqrt_energy(mag):
    """sqrt(E) in J^0.5, with log10 E = 1.5 M + 4.8 (Gutenberg-Richter energy relation)."""
    return 10 ** (0.75 * np.asarray(mag, float) + 2.4)


def _prefix(x):
    """Float prefix sum along the last axis: P[..., d] = x[..., :d].sum()."""
    p = np.zeros(x.shape[:-1] + (x.shape[-1] + 1,), np.float64)
    np.cumsum(x, axis=-1, out=p[..., 1:])
    return p


def _block(a):
    """3 × 3 block sum (cell + its 8 neighbours)."""
    return build_table_mod.neighbour_sum(a) + a


def compute_extra_features(catalog: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Extra features for every grid cell and every week start in `weeks`.

    Returns a DataFrame with columns week, i_lat, i_lon + EXTRA_FEATURES
    (one row per week and cell of the full grid)."""
    origin, end = pd.Timestamp(HISTORY_START), pd.Timestamp(DOWNLOAD_END)
    n_days = (end - origin).days
    df = catalog[(catalog.time >= origin) & (catalog.time < end)
                 & (catalog.mag >= FEATURE_MC - EPS)]
    df = build_table_mod.assign_cells(df)
    n_lat, n_lon = build_table_mod.grid_shape()

    # Daily arrays (n_lat, n_lon, day)
    day = (df.time.dt.normalize() - origin).dt.days.to_numpy()
    idx = (df.i_lat.to_numpy(), df.i_lon.to_numpy(), day)
    mag = df.mag.to_numpy()
    shape = (n_lat, n_lon, n_days)
    cnt, s_mag, s_ben, s_dep = (np.zeros(shape) for _ in range(4))
    max_mag = np.zeros(shape, np.float32)
    np.add.at(cnt, idx, 1)
    np.add.at(s_mag, idx, mag)
    np.add.at(s_ben, idx, benioff_sqrt_energy(mag))
    np.add.at(s_dep, idx, df.depth.fillna(0).to_numpy())
    np.maximum.at(max_mag, idx, mag)
    P_cnt, P_mag, P_ben, P_dep = _prefix(cnt), _prefix(s_mag), _prefix(s_ben), _prefix(s_dep)

    t = (weeks - origin).days.to_numpy()
    assert t.min() >= LONG_WINDOW, "HISTORY_START must be >= 5 years before the first week"

    def win(P, w, lag=0):
        """Sum over [t - w, t - lag) for every week: shape (n_lat, n_lon, n_weeks)."""
        return P[..., t - lag] - P[..., t - w]

    # Regional values from HISTORY_START up to t (whole grid), used as fallbacks
    reg_n = P_cnt[..., t].sum(axis=(0, 1))
    reg_b = aki_b_value(P_mag[..., t].sum(axis=(0, 1)) / np.maximum(reg_n, 1))
    reg_depth = P_dep[..., t].sum(axis=(0, 1)) / np.maximum(reg_n, 1)

    # b-value: 3 × 3 block, last 365 days and last 5 years
    n_b, m_b = _block(win(P_cnt, B_WINDOW)), _block(win(P_mag, B_WINDOW))
    n_l, m_l = _block(win(P_cnt, LONG_WINDOW)), _block(win(P_mag, LONG_WINDOW))
    with np.errstate(divide="ignore", invalid="ignore"):
        b_short = np.where(n_b >= MIN_B_EVENTS, aki_b_value(m_b / n_b), np.nan)
        b_long = np.where(n_l >= MIN_B_EVENTS, aki_b_value(m_l / n_l), np.nan)
    b_long = np.where(np.isnan(b_long), reg_b[None, None, :], b_long)
    b_missing = np.isnan(b_short)
    b_value = np.where(b_missing, b_long, b_short)
    delta_b = np.where(b_missing, 0.0, b_value - b_long)

    # Benioff strain (cell). Windows with no events are set to exactly 0, so that
    # floating-point residue of the prefix-sum difference never enters a log.
    n30, n365 = win(P_cnt, 30), win(P_cnt, 365)
    B30 = np.where(n30 > 0, win(P_ben, 30), 0.0)
    B365 = np.where(n365 > 0, win(P_ben, 365), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        benioff30_log = np.where(B30 > 0, np.log10(B30), 0.0)
        benioff365_log = np.where(B365 > 0, np.log10(B365), 0.0)
        benioff_accel = np.where(B365 > 0, (B30 / 30) / (B365 / 365), 0.0)

    # Rate change: last 90 days vs background [t - 5 y, t - 90 d)
    n90 = win(P_cnt, 90)
    bg = win(P_cnt, LONG_WINDOW, lag=90)
    e90 = bg * 90 / (LONG_WINDOW - 90)
    log_rate_ratio90 = np.log((n90 + 1) / (e90 + 1))

    # Depth, mean magnitude, 5-year maximum magnitude (cell)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_depth365 = np.where(n365 > 0, win(P_dep, 365) / n365, reg_depth[None, None, :])
        mean_mag365 = np.where(n365 > 0, win(P_mag, 365) / n365, 0.0)
    mmax_5y = np.stack([max_mag[..., ti - LONG_WINDOW: ti].max(axis=-1) for ti in t], axis=-1)

    feats = {"b_value": b_value, "b_missing": b_missing.astype(np.int8), "b_long": b_long,
             "delta_b": delta_b, "benioff30_log": benioff30_log,
             "benioff365_log": benioff365_log, "benioff_accel": benioff_accel,
             "log_rate_ratio90": log_rate_ratio90, "mean_depth365": mean_depth365,
             "mmax_5y": mmax_5y.astype(np.float64), "mean_mag365": mean_mag365}
    il, io = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    cols = {"week": np.tile(weeks.to_numpy(), n_lat * n_lon),
            "i_lat": np.repeat(il.ravel(), len(t)),
            "i_lon": np.repeat(io.ravel(), len(t))}
    for k in EXTRA_FEATURES:
        cols[k] = feats[k].reshape(-1, len(t)).ravel()
    out = pd.DataFrame(cols)
    assert np.isfinite(out[EXTRA_FEATURES].to_numpy(float)).all()
    return out


def add_extra_features(table: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """table (from 03_build_table) + EXTRA_FEATURES, same rows in the same order."""
    weeks = pd.DatetimeIndex(np.sort(table.week.unique()))
    extra = compute_extra_features(catalog, weeks)
    out = table.merge(extra, on=["week", "i_lat", "i_lon"], how="left", validate="1:1")
    assert len(out) == len(table) and out[EXTRA_FEATURES].notna().all().all()
    return out
