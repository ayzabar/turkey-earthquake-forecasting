"""Conversion of M >= 4 forecasts to larger magnitudes with the Gutenberg-Richter law.

In two sentences: a weekly probability P4 of at least one M >= 4 event is turned into an
expected number of events lambda4 = -ln(1 - P4) (Poisson assumption); by the
Gutenberg-Richter law the number of events falls by a factor 10^b per magnitude unit, so
lambda_M = lambda4 * 10^(-b (M - 4)) and P_M = 1 - exp(-lambda_M).

The same idea is used in operational aftershock forecasting (Reasenberg & Jones 1989):
the rate of events above a magnitude is a fixed fraction of the rate above a reference
magnitude, and the fraction is set by the b-value.

Functions (pure, no file access):
  scale_probability(p4, b, m_target, m_ref=4.0)   P(M >= m_target) from P(M >= m_ref)
  weekly_targets(catalog, rows, m_min)             y_M = 1 if the cell has an M >= m_min
                                                   event in [week, week + 7 days)
  b_value_se_shi_bolt(mag, mc)                     standard error of the Aki-Utsu b-value
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from config import HORIZON_DAYS

_spec = importlib.util.spec_from_file_location("build_table_ms",
                                               Path(__file__).with_name("03_build_table.py"))
build_table_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_table_mod)

EPS = 1e-9          # tolerance for magnitude thresholds (magnitudes are rounded to 0.1)
P_MAX = 1 - 1e-12   # P4 = 1 would mean an infinite rate
KEY_BASE = 100_000  # larger than any cell id


def scale_probability(p4, b: float, m_target: float, m_ref: float = 4.0):
    """P(at least one M >= m_target) from P(at least one M >= m_ref) in the same window.

    lambda_ref = -ln(1 - p4);  lambda_target = lambda_ref * 10^(-b (m_target - m_ref));
    p_target = 1 - exp(-lambda_target). Works on scalars and arrays; m_target = m_ref
    returns p4 unchanged (up to rounding). For small p4: p_target ~ p4 * 10^(-b dM).
    """
    p4 = np.clip(np.asarray(p4, float), 0.0, P_MAX)
    lam = -np.log1p(-p4) * 10.0 ** (-b * (m_target - m_ref))
    return -np.expm1(-lam)


def weekly_targets(catalog: pd.DataFrame, rows: pd.DataFrame, m_min: float,
                   horizon_days: int = HORIZON_DAYS) -> np.ndarray:
    """0/1 target for every (cell, week) row: at least one event with mag >= m_min in the
    cell during [week, week + horizon_days). Cells are assigned exactly as in
    03_build_table (assign_cells); the window uses calendar days (event time normalised to
    00:00), as build_table does. Returns an int8 array aligned with `rows`."""
    weeks = pd.to_datetime(rows.week)
    ev = catalog[catalog.mag >= m_min - EPS]
    ev = build_table_mod.assign_cells(ev)
    _, n_lon = build_table_mod.grid_shape()
    ev_cell = (ev.i_lat * n_lon + ev.i_lon).to_numpy()
    ev_day = ev.time.dt.normalize().to_numpy()
    # For every distinct week start: the cells with an event in its window.
    # Keys are integers day_number * KEY_BASE + cell.
    days = ev_day.astype("datetime64[D]").astype(np.int64)
    order = np.argsort(days, kind="stable")
    days, ev_cell = days[order], ev_cell[order]
    row_day = weeks.to_numpy().astype("datetime64[D]").astype(np.int64)
    pos_keys = []
    for w in np.unique(row_day):
        lo, hi = np.searchsorted(days, [w, w + horizon_days], side="left")
        pos_keys.append(w * KEY_BASE + np.unique(ev_cell[lo:hi]))
    pos_keys = np.concatenate(pos_keys) if pos_keys else np.array([], np.int64)
    row_keys = row_day * KEY_BASE + rows.cell.to_numpy().astype(np.int64)
    return np.isin(row_keys, pos_keys).astype(np.int8)


def b_value_se_shi_bolt(mag, mc: float) -> float:
    """Shi & Bolt (1982) standard error of the maximum-likelihood b-value:
    sigma_b = 2.30 b^2 sqrt(sum (M_i - mean)^2 / (n (n - 1))), with b from Aki-Utsu
    (binning correction 0.05 for magnitudes rounded to 0.1)."""
    x = np.asarray(mag, float)
    x = x[x >= mc - EPS]
    n = len(x)
    b = np.log10(np.e) / (x.mean() - (mc - 0.05))
    return float(2.30 * b ** 2 * np.sqrt(np.sum((x - x.mean()) ** 2) / (n * (n - 1))))
