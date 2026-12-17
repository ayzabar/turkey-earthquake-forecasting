"""Tests for src/features_extra.py.

1. Leakage: the extra features of week t must NOT change when earthquakes at or after t
   are added (same idea as test_leakage.py); the next week must see them.
2. b-value: on magnitudes sampled from a Gutenberg-Richter distribution with b = 1
   (binned to 0.1 like the catalog), the Aki/Utsu estimator recovers b ~ 1, both
   directly and through the feature pipeline.

Run:  .venv/bin/python -m pytest src/test_features_extra.py -q
"""
import numpy as np
import pandas as pd

from config import FEATURE_MC
from features_extra import EXTRA_FEATURES, aki_b_value, compute_extra_features

WEEKS = pd.date_range("2005-01-03", "2013-12-30", freq="W-MON")


def _catalog(events):
    return pd.DataFrame(events, columns=["time", "lat", "lon", "mag"]).assign(
        time=lambda d: pd.to_datetime(d.time, format="ISO8601"), depth=10.0,
        event_id=lambda d: range(len(d)))


def _gr_magnitudes(n, b, rng):
    """Continuous GR magnitudes above Mc - dM/2, rounded to 0.1 bins (>= Mc)."""
    m = (FEATURE_MC - 0.05) + rng.exponential(1 / (b * np.log(10)), n)
    return np.round(m, 1)


def test_future_events_do_not_change_extra_features():
    rng = np.random.default_rng(0)
    # Background: 400 events in a 3 × 3 block over 2005-2012 so that b is defined
    times = pd.to_datetime("2005-01-01") + pd.to_timedelta(rng.uniform(0, 7 * 365, 400), "D")
    base = [(str(ti), 39.5 + rng.integers(-1, 2), 30.5 + rng.integers(-1, 2), m)
            for ti, m in zip(times, _gr_magnitudes(400, 1.0, rng))]
    t = pd.Timestamp("2012-05-07")  # a Monday
    future = [("2012-05-07 00:00:00", 39.5, 30.5, 6.0),   # exactly at t, same cell
              ("2012-05-09", 40.5, 30.5, 5.5),            # later that week, neighbour
              ("2013-01-01", 39.5, 30.5, 4.0)]
    a = compute_extra_features(_catalog(base), WEEKS)
    b = compute_extra_features(_catalog(base + future), WEEKS)
    fa = a[a.week <= t].set_index(["week", "i_lat", "i_lon"]).sort_index()
    fb = b[b.week <= t].set_index(["week", "i_lat", "i_lon"]).reindex(fa.index)
    np.testing.assert_array_equal(fa[EXTRA_FEATURES].to_numpy(), fb[EXTRA_FEATURES].to_numpy())
    # ...but the next week must see the M6 event
    nxt = b[(b.week == t + pd.Timedelta(days=7)) & (b.i_lat == 4) & (b.i_lon == 5)]
    assert nxt.mmax_5y.iloc[0] == 6.0
    assert nxt.benioff30_log.iloc[0] >= 0.75 * 6.0 + 2.4


def test_aki_b_value_recovers_b_equal_one():
    rng = np.random.default_rng(42)
    m = _gr_magnitudes(20000, 1.0, rng)
    assert abs(aki_b_value(m.mean()) - 1.0) < 0.03


def test_b_value_feature_on_gr_sample():
    rng = np.random.default_rng(7)
    n = 3000
    times = pd.to_datetime("2009-01-01") + pd.to_timedelta(rng.uniform(0, 360, n), "D")
    events = [(str(ti), 39.5, 30.5, m) for ti, m in zip(times, _gr_magnitudes(n, 1.0, rng))]
    f = compute_extra_features(_catalog(events), WEEKS)
    row = f[(f.week == pd.Timestamp("2010-01-04")) & (f.i_lat == 4) & (f.i_lon == 5)].iloc[0]
    assert row.b_missing == 0
    assert abs(row.b_value - 1.0) < 0.06          # ~ 2.5 standard errors (b / sqrt(N))
    # A cell far away has no events -> b is filled and flagged
    far = f[(f.week == pd.Timestamp("2010-01-04")) & (f.i_lat == 0) & (f.i_lon == 0)].iloc[0]
    assert far.b_missing == 1 and far.delta_b == 0.0
