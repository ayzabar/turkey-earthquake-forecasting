"""Sanity checks for src/csep.py (CSEP N-, L-, S-, T- and W-tests) on synthetic data.

Run:  ../.venv/bin/python -m pytest test_csep.py -q   (from src/)
"""
import numpy as np
import pytest
from scipy import stats

from csep import (l_test, l_test_batch, n_test, n_test_batch, poisson_binomial_pmf,
                  s_test, s_test_batch, s_test_bernoulli, sample_conditional_counts, t_w_test)
from metrics_extra import information_gain

N_CELLS, N_WEEKS = 50, 20


def _forecast(rng):
    """Spatially varied weekly probabilities: a few active cells, many quiet ones."""
    cell_rate = np.exp(rng.normal(-4, 1.0, N_CELLS)).clip(1e-4, 0.4)
    p = np.tile(cell_rate, N_WEEKS)
    cells = np.tile(np.arange(N_CELLS), N_WEEKS)
    return p, cells


def test_poisson_binomial_equal_p_is_binomial():
    pmf = poisson_binomial_pmf(np.full(40, 0.15), max_k=40)
    assert np.allclose(pmf, stats.binom.pmf(np.arange(41), 40, 0.15), atol=1e-14)
    assert pmf.sum() == pytest.approx(1.0)


def test_poisson_binomial_matches_simulation():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.3, 200)
    pmf = poisson_binomial_pmf(p)
    sims = (rng.random((100_000, p.size)) < p).sum(1)
    freq = np.bincount(sims, minlength=len(pmf))[:len(pmf)] / len(sims)
    assert np.max(np.abs(freq - pmf)) < 0.005
    k = np.arange(len(pmf))
    assert (k * pmf).sum() == pytest.approx(p.sum(), rel=1e-10)
    assert (k ** 2 * pmf).sum() - p.sum() ** 2 == pytest.approx((p * (1 - p)).sum(), rel=1e-8)


def test_poisson_binomial_batch_equals_single_rows():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 0.2, (3, 60))
    batch = poisson_binomial_pmf(p, max_k=30)
    for i in range(3):
        assert np.allclose(batch[i], poisson_binomial_pmf(p[i], max_k=30))


def test_tests_pass_at_about_nominal_rate_when_outcomes_come_from_forecast():
    rng = np.random.default_rng(3)
    p, cells = _forecast(rng)
    reps = 300
    rej = {"n": 0, "l": 0, "s": 0, "sb": 0}
    for r in range(reps):
        y = (rng.random(p.size) < p).astype(int)
        rej["n"] += n_test(y, p)["n_verdict"] != "pass"
        rej["l"] += l_test(y, p, n_sim=400, seed=r)["l_verdict"] == "reject"
        rej["s"] += s_test(y, p, cells, n_sim=400, seed=r)["s_verdict"] == "reject"
        rej["sb"] += s_test_bernoulli(y, p, cells, n_sim=400, seed=r)["s_bern_verdict"] == "reject"
    # N-test is two-sided (nominal 5 %, conservative for discrete counts), L and S one-sided (2.5 %)
    assert rej["n"] / reps <= 0.08
    assert rej["l"] / reps <= 0.06
    assert rej["s"] / reps <= 0.06
    assert rej["sb"] / reps <= 0.06


def test_n_test_rejects_forecast_scaled_by_three():
    rng = np.random.default_rng(4)
    p, _ = _forecast(rng)
    p = np.tile(p, 5)
    y = (rng.random(p.size) < p).astype(int)
    assert n_test(y, np.minimum(3 * p, 0.99))["n_verdict"] == "too_few"
    assert n_test(y, p / 3)["n_verdict"] == "too_many"
    assert n_test(y, p)["n_verdict"] == "pass"


def test_s_test_rejects_spatially_shuffled_forecast():
    rng = np.random.default_rng(5)
    p, cells = _forecast(rng)
    p, cells = np.tile(p, 5), np.tile(cells, 5)
    y = (rng.random(p.size) < p).astype(int)
    perm = rng.permutation(N_CELLS)
    p_shuffled = p.reshape(-1, N_CELLS)[:, perm].ravel()
    assert s_test(y, p, cells, seed=0)["s_verdict"] == "pass"
    assert s_test(y, p_shuffled, cells, seed=0)["s_verdict"] == "reject"
    assert s_test_bernoulli(y, p, cells, seed=0)["s_bern_verdict"] == "pass"
    assert s_test_bernoulli(y, p_shuffled, cells, seed=0)["s_bern_verdict"] == "reject"
    # the shuffled forecast has the right total, so it still passes the N-test
    assert n_test(y, p_shuffled)["n_verdict"] == "pass"


def test_conditional_sampler_matches_rejection_sampling():
    rng = np.random.default_rng(9)
    p = rng.uniform(0.05, 0.6, (4, 6))           # 4 cells x 6 weeks
    total = 7
    pmf = poisson_binomial_pmf(p, max_k=6)
    exact = sample_conditional_counts(pmf, total, 100_000, rng)
    assert (exact.sum(1) == total).all()
    raw = (rng.random((400_000,) + p.shape) < p).sum(2)  # unconditional cell counts
    kept = raw[raw.sum(1) == total]
    assert len(kept) > 20_000
    assert np.allclose(exact.mean(0), kept.mean(0), atol=0.03)
    assert np.allclose(exact.var(0), kept.var(0), atol=0.05)


def test_batch_versions_agree_with_single_versions():
    rng = np.random.default_rng(6)
    p = rng.uniform(0.001, 0.2, (8, N_CELLS))
    y = (rng.random(p.shape) < p).astype(int)
    nb = n_test_batch(y, p)
    lb = l_test_batch(y, p, n_sim=4000, seed=0)
    for i in range(len(p)):
        single = n_test(y[i], p[i])
        assert nb["delta1"][i] == pytest.approx(single["delta1"], abs=1e-12)
        assert nb["delta2"][i] == pytest.approx(single["delta2"], abs=1e-12)
        assert lb[i] == pytest.approx(l_test(y[i], p[i], n_sim=4000, seed=1)["gamma"], abs=0.05)
    assert (nb["size_too_many"] <= 0.025 + 1e-12).all() and (nb["size_too_few"] <= 0.025 + 1e-12).all()
    zb = s_test_batch(np.zeros_like(y), p, n_sim=100)
    assert np.isnan(zb).all()


def test_t_test_of_forecast_against_itself_gives_zero_gain():
    rng = np.random.default_rng(7)
    p, _ = _forecast(rng)
    y = (rng.random(p.size) < p).astype(int)
    res = t_w_test(y, p, p)
    assert res["ig_per_event_bits"] == 0
    assert res["t_p_two_sided"] == 1.0 and res["w_p_two_sided"] == 1.0


def test_t_test_prefers_true_forecast_and_matches_information_gain():
    rng = np.random.default_rng(8)
    p, _ = _forecast(rng)
    p = np.tile(p, 20)
    y = (rng.random(p.size) < p).astype(int)
    flat = np.full_like(p, p.mean())
    res = t_w_test(y, p, flat)
    assert res["ig_per_event_bits"] == pytest.approx(
        information_gain(y, p, flat)["ig_per_event_bits"], rel=1e-10)
    assert res["ig_per_event_bits"] > 0 and res["t_p_one_sided"] < 0.01
    assert res["w_p_two_sided"] < 0.01
    back = t_w_test(y, flat, p)
    assert back["ig_per_event_bits"] == pytest.approx(-res["ig_per_event_bits"])
    assert back["t_stat"] == pytest.approx(-res["t_stat"])
