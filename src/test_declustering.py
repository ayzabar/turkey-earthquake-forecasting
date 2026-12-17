"""Tests for the Gardner-Knopoff declustering on a small synthetic catalog.

Run (from src/):  ../.venv/bin/python -m pytest test_declustering.py -q
"""
import numpy as np
import pandas as pd

from declustering import gardner_knopoff, gk_distance_km, gk_duration_days


def test_window_sizes():
    np.testing.assert_allclose(gk_distance_km([4, 7]), [30.1, 70.0], rtol=0.02)
    np.testing.assert_allclose(gk_duration_days([4, 5, 7]), [41.4, 145.0, 918.0], rtol=0.02)


def test_synthetic_sequence():
    # M6 mainshock at (39.0, 30.0): L(6) ~ 53 km, T(6) ~ 507 days
    events = [
        ("main",       "2010-05-01 12:00", 39.00, 30.00, 6.0),
        ("after_1h",   "2010-05-01 13:00", 39.05, 30.05, 4.5),   # ~7 km, 1 h later
        ("after_3d",   "2010-05-04 00:00", 39.20, 30.10, 4.0),   # ~24 km
        ("after_60d",  "2010-06-30 00:00", 38.80, 30.20, 3.5),   # ~28 km
        ("fore_2d",    "2010-04-29 08:00", 39.02, 29.98, 3.8),   # foreshock, ~3 km
        ("far_away",   "2010-05-02 00:00", 41.00, 35.00, 4.2),   # ~480 km away
        ("much_later", "2013-01-01 00:00", 39.00, 30.00, 4.0),   # ~2.7 years later
    ]
    cat = pd.DataFrame(events, columns=["name", "time", "lat", "lon", "mag"]).set_index("name")
    cat["time"] = pd.to_datetime(cat.time)
    res = gardner_knopoff(cat.sample(frac=1, random_state=0))   # input order must not matter
    keep = res.is_mainshock
    assert keep["main"] and keep["far_away"] and keep["much_later"]
    for name in ["after_1h", "after_3d", "after_60d", "fore_2d"]:
        assert not keep[name], name
        assert res.cluster_mainshock[name] == "main"
    assert keep.sum() == 3
