"""Leakage test: the features of week t must NOT change when an earthquake at or
after t is added; only the target (and later weeks) may change.

Run:  .venv/bin/python -m pytest src/test_leakage.py -q
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("build_table",
                                               Path(__file__).with_name("03_build_table.py"))
build_table_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_table_mod)

FEATURES = ["n7", "n30", "n90", "n365", "mmax7", "mmax30", "mmax90", "mmax365",
            "days_since_m4", "nbr_n7", "nbr_n30", "clim_prob"]


def _catalog(events):
    return pd.DataFrame(events, columns=["time", "lat", "lon", "mag"]).assign(
        time=lambda d: pd.to_datetime(d.time, format="ISO8601"), depth=10.0,
        event_id=lambda d: range(len(d)))


def test_future_event_does_not_change_features():
    base = [("2004-06-01", 39.5, 30.5, 4.5), ("2010-03-03", 39.5, 30.5, 3.5),
            ("2015-01-01", 38.5, 31.5, 5.0)]
    t = pd.Timestamp("2012-05-07")  # a Monday
    a = build_table_mod.build_table(_catalog(base))
    # Add a large event exactly at t (same cell) and one later that week (neighbouring cell)
    b = build_table_mod.build_table(_catalog(base + [("2012-05-07 00:00:00", 39.5, 30.5, 6.0),
                                                     ("2012-05-09", 40.5, 30.5, 5.5)]))
    fa = a[a.week == t].set_index("cell").sort_index()
    fb = b[b.week == t].set_index("cell").reindex(fa.index)
    np.testing.assert_array_equal(fa[FEATURES].to_numpy(), fb[FEATURES].to_numpy())
    # ...but the target must change: the cell has an M >= 4 event that week
    cell = fa.index[fa.i_lat.eq(4) & fa.i_lon.eq(5)][0]
    assert fb.loc[cell, "y"] == 1
    # and the next week's features must see the event
    nxt = b[(b.week == t + pd.Timedelta(days=7)) & (b.i_lat == 4) & (b.i_lon == 5)]
    assert nxt.n7.iloc[0] == 1 and nxt.mmax7.iloc[0] == 6.0
