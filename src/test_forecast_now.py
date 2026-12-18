"""Tests for src/21_forecast_now.py (prospective forecast system).

1. Consistency: the features the forecast code computes for a week must equal the rows
   of table.parquet exactly (same features as the evaluated models), for several
   historical weeks and every active cell; the cleaning of downloaded events must give
   catalog_clean.parquet when applied to the raw EMSC file.
2. Leakage: events at or after the week start t never change the features of week t,
   and training rows never have a target window that ends after the data cutoff.
3. Protocol: `forecast` refuses a week that has already started (without
   --retrospective) and a non-Monday; `evaluate` refuses a week that has not ended.

Tests that need data/processed (not in git) are skipped if the files are missing.

Run:  .venv/bin/python -m pytest src/test_forecast_now.py -q
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import PROCESSED_DIR, RAW_DIR
from evaluation import FEATURES

_spec = importlib.util.spec_from_file_location("forecast_now",
                                               Path(__file__).with_name("21_forecast_now.py"))
fc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc)

CATALOG = PROCESSED_DIR / "catalog_clean.parquet"
TABLE = PROCESSED_DIR / "table.parquet"
needs_data = pytest.mark.skipif(not (CATALOG.exists() and TABLE.exists()),
                                reason="data/processed not available")
# First week, an ordinary week, the first test week, the Kahramanmaras week and the week
# after it, and the last week of the table.
WEEKS = ["2005-01-03", "2012-05-07", "2020-01-06", "2023-02-06", "2023-02-13", "2026-12-07"]


@pytest.fixture(scope="module")
def data():
    return pd.read_parquet(CATALOG), pd.read_parquet(TABLE)


@needs_data
@pytest.mark.parametrize("week", WEEKS)
def test_features_match_table(data, week):
    catalog, table = data
    active = sorted(table.cell.unique())
    got = fc.features_for_week(catalog, pd.Timestamp(week), active)
    ref = table[table.week == week].drop(columns="y").sort_values("cell").reset_index(drop=True)
    assert len(got) == len(active) == 136
    pd.testing.assert_frame_equal(got, ref)  # exact: values, dtypes, column order


@needs_data
def test_live_table_matches_table_for_all_weeks(data):
    """The whole table rebuilt with a later end date equals table.parquet on its weeks."""
    catalog, table = data
    live = fc.build_table_until(catalog, pd.Timestamp("2026-12-17") + pd.Timedelta(days=60),
                                sorted(table.cell.unique()))
    live = live[live.week <= table.week.max()].reset_index(drop=True)
    pd.testing.assert_frame_equal(live[FEATURES + ["cell", "week"]],
                                  table[FEATURES + ["cell", "week"]])


@needs_data
def test_events_at_or_after_t_do_not_change_features(data):
    catalog, table = data
    active = sorted(table.cell.unique())
    week = pd.Timestamp("2026-12-07")
    fake = pd.DataFrame({
        "event_id": ["fake1", "fake2", "fake3"],
        "time": pd.to_datetime(["2026-12-07 00:00:00", "2026-12-09 12:00:00", "2027-01-05 00:00:00"]),
        "lat": [39.5, 40.5, 39.5], "lon": [30.5, 30.5, 31.5], "depth": 10.0,
        "mag": [6.5, 5.0, 4.5], "mag_type": "mw"})
    more = fc.merge_catalogs(catalog, fake)
    a = fc.features_for_week(catalog, week, active)
    b = fc.features_for_week(more, week, active)
    pd.testing.assert_frame_equal(a, b)
    # A cutoff before t (prospective issue on Sunday) also hides later events.
    c = fc.features_for_week(more, week, active, cutoff=pd.Timestamp("2026-12-06 18:00"))
    d = fc.features_for_week(catalog[catalog.time < "2026-12-06 18:00"], week, active)
    pd.testing.assert_frame_equal(c, d)
    # ...but the following week sees the event at t
    nxt = fc.features_for_week(more, week + pd.Timedelta(days=7), active)
    cell = int(np.flatnonzero((nxt.lat_center == 39.5) & (nxt.lon_center == 30.5))[0])
    assert nxt.loc[cell, "mmax7"] == 6.5


@needs_data
def test_training_rows_end_before_cutoff(data):
    catalog, table = data
    active = sorted(table.cell.unique())
    week = pd.Timestamp("2027-01-04")
    cutoff = pd.Timestamp("2027-01-03 20:00")
    live = fc.live_table_for(catalog, week, active, cutoff)
    rows = fc.training_rows(table, live, cutoff)
    assert (rows.week + pd.Timedelta(days=7) <= cutoff).all()
    assert rows.week.max() == pd.Timestamp("2026-12-21")  # weeks after table.parquet added
    assert len(rows) == len(rows.drop_duplicates(["cell", "week"]))
    assert rows.cell.nunique() == 136


@pytest.mark.skipif(not ((RAW_DIR / "catalog_emsc.csv").exists() and CATALOG.exists()),
                    reason="raw catalog not available")
def test_clean_frame_reproduces_catalog_clean():
    got = fc.clean_frame(pd.read_csv(RAW_DIR / "catalog_emsc.csv"))
    got["time"] = got["time"].astype("datetime64[us]")
    pd.testing.assert_frame_equal(got, pd.read_parquet(CATALOG), check_dtype=False)


def test_merge_keeps_base_version():
    base = pd.DataFrame({"event_id": ["a", "b"], "time": pd.to_datetime(["2026-01-01",
                                                                         "2026-01-02"]),
                         "lat": 39.0, "lon": 30.0, "depth": 5.0, "mag": [4.0, 3.5],
                         "mag_type": "ml"})
    new = base.iloc[[1]].assign(mag=3.9)
    new = pd.concat([new, base.iloc[[0]].assign(event_id="c", time=pd.Timestamp("2026-01-03"))])
    merged = fc.merge_catalogs(base, new)
    assert list(merged.event_id) == ["a", "b", "c"]
    assert merged.set_index("event_id").loc["b", "mag"] == 3.5


def test_forecast_refuses_past_week(monkeypatch):
    def no_download(*args, **kwargs):
        raise AssertionError("must refuse before downloading")
    monkeypatch.setattr(fc.download_mod, "download_chunk", no_download)
    with pytest.raises(SystemExit, match="already started"):
        fc.main(["forecast", "--week", "2026-12-14"])
    with pytest.raises(SystemExit, match="Monday"):
        fc.main(["forecast", "--week", "2030-01-02", "--retrospective"])
    with pytest.raises(SystemExit, match="only allowed with --retrospective"):
        fc.main(["forecast", "--week", "2099-01-05", "--offline"])
    with pytest.raises(SystemExit, match="Too early"):
        fc.main(["evaluate", "--week", "2099-01-05"])


def test_score_week():
    f = pd.DataFrame({"p_climatology": [0.1, 0.1, 0.1, 0.1],
                      "p_logistic_regression": [0.5, 0.1, 0.1, 0.05],
                      "p_gradient_boosting": [0.1, 0.1, 0.1, 0.1]})
    y = pd.Series([1, 0, 0, 0])
    s = fc.score_week(f, y).set_index("model")
    assert s.loc["Climatology", "bss_vs_climatology"] == 0
    assert s.loc["Logistic regression", "bss_vs_climatology"] > 0
    ll = np.log(0.5) + 2 * np.log(0.9) + np.log(0.95)
    assert np.isclose(s.loc["Logistic regression", "log_likelihood"], ll)
    assert s.loc["Logistic regression", "observed_positive_cells"] == 1
    assert np.isclose(s.loc["Logistic regression", "expected_positive_cells"], 0.75)
