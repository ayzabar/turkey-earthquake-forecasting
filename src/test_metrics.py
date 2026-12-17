"""Sanity checks for the evaluation metrics.

Run:  .venv/bin/python -m pytest src/test_metrics.py -q
"""
import numpy as np
import pandas as pd
import pytest

from evaluation import brier, brier_skill, fit_climatology, time_split

Y = np.array([0, 0, 1, 0, 1, 0, 0, 0])
REF = np.full(len(Y), Y.mean())


def test_brier_perfect_and_worst():
    assert brier(Y, Y) == 0.0
    assert brier(Y, 1 - Y) == 1.0


def test_skill_score_reference_points():
    assert brier_skill(Y, REF, REF) == pytest.approx(0.0)   # as good as the reference
    assert brier_skill(Y, Y, REF) == pytest.approx(1.0)     # perfect forecast
    assert brier_skill(Y, 1 - Y, REF) < 0                   # worse than the reference


def test_climatology_never_zero():
    train = pd.DataFrame({"cell": [1] * 10 + [2] * 10, "y": [0] * 10 + [1, 0] * 5})
    clim = fit_climatology(train)
    assert 0 < clim[1] < clim[2] < 0.5


def test_time_split_has_no_overlap():
    weeks = pd.date_range("2005-01-03", "2022-01-01", freq="W-MON")
    table = pd.DataFrame({"week": weeks, "y": 0})
    train, valid, test = time_split(table)
    h = pd.Timedelta(days=7)
    assert (train.week + h).max() <= valid.week.min()
    assert (valid.week + h).max() <= test.week.min()
