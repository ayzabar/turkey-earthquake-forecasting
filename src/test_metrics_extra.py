"""Sanity checks for src/metrics_extra.py (Molchan diagram, information gain, bootstrap).

Run:  .venv/bin/python -m pytest src/test_metrics_extra.py -q
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from metrics_extra import (block_bootstrap, bootstrap_weights, extended_metrics,
                           information_gain, model_pairs, molchan_area_skill, molchan_curve,
                           summarise_bootstrap, week_blocks)

RNG = np.random.default_rng(0)
N = 20000
Y = (RNG.random(N) < 0.1).astype(int)
WEEKS = pd.Timestamp("2020-01-06") + pd.to_timedelta(np.arange(N) // 50 * 7, unit="D")


def test_molchan_random_forecast_is_near_diagonal():
    p = RNG.random(N)
    tau, nu = molchan_curve(Y, p)
    assert tau[0] == 0 and nu[0] == 1 and tau[-1] == pytest.approx(1) and nu[-1] == pytest.approx(0)
    assert np.max(np.abs(nu - (1 - tau))) < 0.06
    assert molchan_area_skill(Y, p) == pytest.approx(0.5, abs=0.03)


def test_molchan_perfect_forecast_goes_to_origin():
    tau, nu = molchan_curve(Y, Y)
    rate = Y.mean()
    # all events are caught as soon as the alarmed fraction reaches the event rate
    assert nu[tau <= rate + 1e-12].min() == 0.0
    assert molchan_area_skill(Y, Y) == pytest.approx(1 - rate / 2)


def test_molchan_constant_forecast_is_diagonal():
    assert molchan_area_skill(Y, np.full(N, 0.1)) == pytest.approx(0.5)


def test_molchan_identity_with_roc_auc():
    p = Y * 0.3 + RNG.random(N)
    rate = Y.mean()
    expected = (1 - rate) * roc_auc_score(Y, p) + rate / 2
    assert molchan_area_skill(Y, p) == pytest.approx(expected)


def test_climatology_weighted_molchan_puts_reference_on_diagonal():
    """If events really happen with the climatology rates, the climatology forecast
    has skill in the plain diagram but none against itself in the weighted one."""
    clim = RNG.random(N) * 0.3
    y = (RNG.random(N) < clim).astype(int)
    assert molchan_area_skill(y, clim) > 0.6
    assert molchan_area_skill(y, clim, tau_weights=clim) == pytest.approx(0.5, abs=0.02)
    p = np.round(RNG.random(N), 1)  # ties are handled
    assert 0 <= molchan_area_skill(Y, p, tau_weights=clim) <= 1


def test_information_gain_zero_when_forecast_equals_reference():
    p = RNG.random(N) * 0.2
    ig = information_gain(Y, p, p)
    assert ig["ig_per_event_bits"] == 0.0 and ig["prob_gain"] == 1.0


def test_information_gain_sign_and_units():
    ref = np.full(N, Y.mean())
    good = np.where(Y == 1, 0.5, 0.05)
    ig = information_gain(Y, good, ref)
    assert ig["ig_per_event_bits"] > 0
    assert ig["ig_per_event_bits"] == pytest.approx(ig["ig_per_event_nats"] / np.log(2))
    assert ig["prob_gain"] == pytest.approx(np.exp(ig["ig_per_event_nats"]))
    assert information_gain(Y, 1 - good, ref)["ig_per_event_bits"] < 0
    # extreme forecasts are clipped, so no infinities
    assert np.isfinite(information_gain(Y, 1 - Y, ref)["ig_per_event_bits"])


def test_fast_ranking_metrics_match_sklearn_with_ties():
    p = np.round(RNG.random(N) * 0.3 + Y * 0.1, 2)
    m = extended_metrics(Y, p, np.full(N, Y.mean()))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(Y, p))
    assert m["pr_auc"] == pytest.approx(average_precision_score(Y, p))


def test_bootstrap_weights_match_resampling_and_sklearn_weights():
    blocks = week_blocks(WEEKS, 4)
    assert blocks.max() + 1 == int(np.ceil(N / 50 / 4))
    w = next(bootstrap_weights(blocks, 1, seed=1))
    assert w.sum() == pytest.approx(N, rel=0.2)
    p = RNG.random(N) + Y * 0.5
    boot = block_bootstrap(Y, {"ref": np.full(N, 0.1), "m": p}, "ref", WEEKS, 4, 1, seed=1)
    row = boot[boot.model == "m"].iloc[0]
    assert row.roc_auc == pytest.approx(roc_auc_score(Y, p, sample_weight=w))
    assert row.pr_auc == pytest.approx(average_precision_score(Y, p, sample_weight=w))


def test_bootstrap_identical_forecasts_give_zero_difference():
    p = RNG.random(N) * 0.2 + Y * 0.1
    fc = {"ref": np.full(N, Y.mean()), "a": p, "b": p.copy()}
    boot = block_bootstrap(Y, fc, "ref", WEEKS, 4, 200)
    point = {k: extended_metrics(Y, v, fc["ref"]) for k, v in fc.items()}
    s = summarise_bootstrap(boot, point, [("a", "b")])
    d = s[s.kind == "difference"]
    assert (d.ci_low == 0).all() and (d.ci_high == 0).all()


def test_bootstrap_constant_difference_ci_is_narrow_and_centred():
    """b is a with every log-likelihood term shifted by the same amount, so the
    information-gain difference per event is a constant that must be recovered."""
    ref = np.full(N, Y.mean())
    a = np.where(Y == 1, 0.4, 0.05)
    b = np.where(Y == 1, 0.2, 0.05)   # same on non-events, half the probability on events
    fc = {"ref": ref, "a": a, "b": b}
    boot = block_bootstrap(Y, fc, "ref", WEEKS, 4, 300)
    point = {k: extended_metrics(Y, v, ref) for k, v in fc.items()}
    s = summarise_bootstrap(boot, point, [("a", "b")])
    d = s[(s.kind == "difference") & (s.metric == "ig_per_event_bits")].iloc[0]
    assert d.estimate == pytest.approx(1.0)       # log2(0.4 / 0.2) = 1 bit per event
    assert d.ci_low == pytest.approx(1.0) and d.ci_high == pytest.approx(1.0)
    assert d.p_le0 == 0.0
    # a noisy model: the CI must contain the full-sample estimate
    m = s[(s.kind == "model") & (s.name == "a") & (s.metric == "bss")].iloc[0]
    assert m.ci_low <= m.estimate <= m.ci_high


def test_model_pairs_order():
    assert model_pairs(["C", "LR", "GB"], "C") == [("LR", "C"), ("GB", "C"), ("LR", "GB")]
