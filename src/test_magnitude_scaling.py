"""Tests for src/magnitude_scaling.py (Gutenberg-Richter conversion to larger magnitudes).

1. scale_probability: identity for m_target = m_ref, stays in [0, 1), reduces to
   p * 10^(-b dM) for small p, decreases with the target magnitude.
2. weekly_targets: reproduces table.y exactly for M = 4.0 and gives y_5 <= y_4
   (skipped if data/processed is missing).

Run:  ../.venv/bin/python -m pytest test_magnitude_scaling.py -q   (from src/)
"""
import numpy as np
import pandas as pd
import pytest

from config import PROCESSED_DIR
from magnitude_scaling import b_value_se_shi_bolt, scale_probability, weekly_targets

CATALOG = PROCESSED_DIR / "catalog_clean.parquet"
TABLE = PROCESSED_DIR / "table.parquet"
needs_data = pytest.mark.skipif(not (CATALOG.exists() and TABLE.exists()),
                                reason="data/processed not available")

P_GRID = np.array([0.0, 1e-6, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.999, 1.0])


def test_identity_at_reference_magnitude():
    got = scale_probability(P_GRID[:-1], b=1.1, m_target=4.0)
    np.testing.assert_allclose(got, P_GRID[:-1], rtol=1e-12, atol=1e-15)
    assert scale_probability(0.3, b=0.8, m_target=5.5, m_ref=5.5) == pytest.approx(0.3)


@pytest.mark.parametrize("m_target", [4.5, 5.0, 6.0, 7.0])
@pytest.mark.parametrize("b", [0.8, 1.0, 1.2])
def test_probabilities_in_unit_interval(m_target, b):
    got = scale_probability(P_GRID, b=b, m_target=m_target)
    assert np.all(got >= 0) and np.all(got < 1)
    assert np.all(got <= P_GRID)            # a larger magnitude is never more likely
    assert np.all(np.diff(got) >= 0)        # monotone in p4


def test_small_p_limit():
    p = np.array([1e-7, 1e-5, 1e-4])
    for b, dm in [(1.0, 1.0), (1.1, 2.0), (0.9, 0.5)]:
        np.testing.assert_allclose(scale_probability(p, b, 4.0 + dm), p * 10 ** (-b * dm),
                                   rtol=1e-3)


def test_decreasing_in_target_magnitude():
    got = [float(scale_probability(0.2, 1.0, m)) for m in (4.0, 5.0, 6.0, 7.0)]
    assert got == sorted(got, reverse=True)
    # exact value: lambda4 = -ln(0.8); lambda5 = lambda4 / 10
    assert got[1] == pytest.approx(1 - 0.8 ** 0.1)


def test_shi_bolt_standard_error():
    rng = np.random.default_rng(0)
    # Synthetic GR magnitudes with b = 1, rounded to 0.1 like the catalog
    mag = np.round(3.15 + rng.exponential(np.log10(np.e), 20000), 1)
    se = b_value_se_shi_bolt(mag, 3.2)
    assert 0.005 < se < 0.01   # ~ b / sqrt(n) = 0.007


def test_weekly_targets_toy_catalog():
    cat = pd.DataFrame({
        "time": pd.to_datetime(["2020-01-06 00:00", "2020-01-12 23:59", "2020-01-13 00:00",
                                "2020-01-08 12:00"]),
        "lat": [40.5, 40.5, 40.5, 38.2], "lon": [30.5, 30.5, 30.5, 27.9],
        "mag": [4.0, 5.0, 6.1, 4.9]})
    # cell = i_lat * 20 + i_lon with REGION lat 35-43, lon 25-45
    c1, c2 = 5 * 20 + 5, 3 * 20 + 2
    rows = pd.DataFrame({"cell": [c1, c1, c2, c2],
                         "week": pd.to_datetime(["2020-01-06", "2020-01-13"] * 2)})
    assert weekly_targets(cat, rows, 4.0).tolist() == [1, 1, 1, 0]
    assert weekly_targets(cat, rows, 5.0).tolist() == [1, 1, 0, 0]
    assert weekly_targets(cat, rows, 6.0).tolist() == [0, 1, 0, 0]


@pytest.fixture(scope="module")
def data():
    return pd.read_parquet(CATALOG), pd.read_parquet(TABLE)


@needs_data
def test_weekly_targets_match_table_for_m4(data):
    catalog, table = data
    y4 = weekly_targets(catalog, table, 4.0)
    np.testing.assert_array_equal(y4, table.y.to_numpy())


@needs_data
def test_larger_magnitude_targets_are_nested(data):
    catalog, table = data
    y4 = weekly_targets(catalog, table, 4.0)
    y5 = weekly_targets(catalog, table, 5.0)
    y6 = weekly_targets(catalog, table, 6.0)
    assert np.all(y5 <= y4) and np.all(y6 <= y5)
    assert 0 < y6.sum() < y5.sum() < y4.sum()
