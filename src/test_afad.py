"""Tests for 27_afad_replication.py: cleaning of the AFAD export, event matching and
target agreement.

Run:  cd src && ../.venv/bin/python -m pytest test_afad.py -q
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("afad_replication",
                                               Path(__file__).with_name("27_afad_replication.py"))
afad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(afad)

COLLAPSE = "\u00c7\u00f6kme"     # "Cokme" with c-cedilla


def _raw(rows):
    cols = ["eventDate", "latitude", "longitude", "depth", "magnitude", "magnitudeType",
            "eventType", "id"]
    return pd.DataFrame(rows, columns=cols)


def test_clean_drops_explosions_collapses_and_outside_region():
    raw = _raw([("2010-01-01T00:00:00", 39.0, 30.0, 10.0, 3.4, "Md", "Deprem", 1),
                ("2011-10-23T10:41:00", 38.7, 43.4, 5.0, 4.1, "Ml", "Bilinmeyen", 2),
                ("2012-01-01T00:00:00", 39.0, 30.0, 0.0, 3.1, "Ml", "Patlama", 3),
                ("2024-01-01T00:00:00", 39.0, 30.0, 0.0, 3.0, "ML", COLLAPSE, 4),
                ("2015-01-01T00:00:00", 39.0, 45.0, 5.0, 3.5, "ML", "Deprem", 5),   # lon 45
                ("2015-01-02T00:00:00", 43.0, 30.0, 5.0, 3.5, "ML", "Deprem", 6)])  # lat 43
    cat, counts = afad.clean_afad(raw)
    assert list(cat.event_id) == ["1", "2"]
    assert list(cat.event_type) == ["earthquake", "unknown"]
    assert counts["raw"] == 6 and counts["after_type_filter"] == 4
    assert counts["after_region"] == 2
    assert counts["type_explosion"] == 1 and counts["type_collapse"] == 1
    assert set(afad.CLEAN_COLS) <= set(cat.columns)
    assert str(cat.time.dtype).startswith("datetime64")
    np.testing.assert_allclose(cat.mag, [3.4, 4.1])
    for col in ["event_id", "mag_type", "event_type"]:
        assert all(s.isascii() for s in cat[col])


def test_clean_rejects_unknown_event_type():
    raw = _raw([("2010-01-01T00:00:00", 39.0, 30.0, 10.0, 3.4, "Md", "Heyelan", 1)])
    with pytest.raises(ValueError):
        afad.clean_afad(raw)


def _cat(rows):
    return pd.DataFrame(rows, columns=["time", "lat", "lon"]).assign(
        time=lambda d: pd.to_datetime(d.time))


def test_match_events_toy():
    a = _cat([("2010-01-01 00:00:00", 39.0, 30.0),    # two candidates: nearer one wins
              ("2010-01-01 00:00:05", 39.0, 30.0),    # its best candidate is taken -> other
              ("2010-01-01 01:00:00", 39.0, 30.0),    # 31 s away: no match
              ("2010-01-01 02:00:00", 39.0, 30.0)])   # 0.6 deg (~67 km) away: no match
    b = _cat([("2010-01-01 00:00:02", 39.01, 30.0),   # b0: closest to a0 and a1
              ("2010-01-01 00:00:20", 39.1, 30.0),    # b1
              ("2010-01-01 01:00:31", 39.0, 30.0),    # b2
              ("2010-01-01 02:00:00", 39.6, 30.0)])   # b3
    match, dt, dist, n_cand = afad.match_events(a, b)
    # a0 - b0: score 2/30 + 1.1/50; a1 - b0: 3/30 + 1.1/50 -> a0 gets b0, a1 gets b1
    assert list(match) == [0, 1, -1, -1]
    assert list(n_cand) == [2, 2, 0, 0]
    assert dt[0] == pytest.approx(-2.0) and dt[1] == pytest.approx(-15.0)
    assert dist[0] == pytest.approx(1.11, abs=0.01)
    assert np.isnan(dt[2]) and np.isnan(dist[3])


def test_match_is_one_to_one_and_symmetric_in_order():
    a = _cat([("2010-01-01 00:00:10", 39.0, 30.0), ("2010-01-01 00:00:00", 39.0, 30.0)])
    b = _cat([("2010-01-01 00:00:01", 39.0, 30.0)])
    match, _, _, _ = afad.match_events(a, b)
    assert list(match) == [-1, 0]                  # only the nearer AFAD event gets it


def test_agreement_and_kappa():
    r = afad.agreement([1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0])
    assert (r["pos_both"], r["only_afad"], r["only_emsc"]) == (1, 1, 1)
    assert r["agreement"] == pytest.approx(4 / 6)
    pe = (2 / 6) ** 2 + (4 / 6) ** 2
    assert r["kappa"] == pytest.approx((4 / 6 - pe) / (1 - pe))
    assert afad.agreement([1, 0, 1], [1, 0, 1])["kappa"] == pytest.approx(1.0)
