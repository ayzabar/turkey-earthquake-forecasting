"""Tests for the ETAS model (src/etas.py).

  1. The analytic gradient of the log-likelihood matches finite differences.
  2. On a catalog SIMULATED from known parameters, the log-likelihood is higher at the
     true parameters than at perturbed ones, and the fit roughly recovers them.
  3. Leakage: an earthquake at or after the week start t does not change the forecast
     for week t (but an earlier one does).
  4. Spatial integral: a kernel fully inside a huge rectangle has mass F(R_CUT).

Run (from src/):  ../.venv/bin/python -m pytest test_etas.py -q
"""
import numpy as np
import pytest

import etas

REGION = {"lat_min": 38.0, "lat_max": 40.0, "lon_min": 30.0, "lon_max": 32.0}
TRUE = {"mu": 0.3, "K": 0.15, "alpha": 1.3, "c": 0.02, "p": 1.15, "D": 4.0, "q": 1.7,
        "gamma": 0.8}
B_VALUE, M_MAX, T_END, T_START_FIT = 1.0, 7.0, 3000.0, 500.0


def simulate(par, region, t_end, seed=0):
    """Branching simulation of the (truncated) ETAS model in a small box. Magnitudes above
    Mc follow Gutenberg-Richter (b = 1, truncated at M_MAX - Mc = 3.8 units above Mc).
    Omori times are drawn from the kernel truncated at T_CUT; children beyond R_CUT, outside
    the box or after t_end are dropped and do not reproduce, as the likelihood assumes."""
    rng = np.random.default_rng(seed)
    beta = B_VALUE * np.log(10)

    def mags(n):  # magnitude above Mc, truncated exponential
        u = rng.random(n)
        return -np.log(1 - u * (1 - np.exp(-beta * (M_MAX - 3.2)))) / beta

    n_bg = rng.poisson(par["mu"] * t_end)
    gen = {"t": rng.random(n_bg) * t_end,
           "lat": rng.uniform(region["lat_min"], region["lat_max"], n_bg),
           "lon": rng.uniform(region["lon_min"], region["lon_max"], n_bg),
           "m": mags(n_bg)}
    events = [gen]
    while len(gen["t"]):
        n_child = rng.poisson(etas.productivity(gen["m"], par["K"], par["alpha"]))
        parent = np.repeat(np.arange(len(gen["t"])), n_child)
        n = len(parent)
        u = rng.random(n)   # Omori truncated at T_CUT: invert G(x) = E(s, l(x)) / E(s, l(T))
        s = 1 - par["p"]
        e_t = etas._expm1_ratio(s, np.log1p(etas.T_CUT / par["c"]))[0]
        dt = par["c"] * np.expm1(np.log1p(s * u * e_t) / s)
        sig = par["D"] * np.exp(par["gamma"] * gen["m"][parent])
        u = rng.random(n)   # distance: inverse CDF of F(r) = 1 - (1 + r^2/s)^(1-q)
        r = np.sqrt(sig * ((1 - u) ** (1 / (1 - par["q"])) - 1))
        ang = rng.random(n) * 2 * np.pi
        lat0 = gen["lat"][parent]
        child = {"t": gen["t"][parent] + dt,
                 "lat": lat0 + r * np.sin(ang) / etas.KM_PER_DEG,
                 "lon": gen["lon"][parent] + r * np.cos(ang)
                 / (etas.KM_PER_DEG * np.cos(np.radians(lat0))),
                 "m": mags(n)}
        ok = ((r <= etas.R_CUT) & (child["t"] < t_end)
              & (child["lat"] > region["lat_min"]) & (child["lat"] < region["lat_max"])
              & (child["lon"] > region["lon_min"]) & (child["lon"] < region["lon_max"]))
        gen = {k: v[ok] for k, v in child.items()}
        events.append(gen)
    return {k: np.concatenate([e[k] for e in events]) for k in ("t", "lat", "lon", "m")}


@pytest.fixture(scope="module")
def sim_data():
    cat = simulate(TRUE, REGION, T_END)
    return etas.prepare_fit_data(cat["t"], cat["lat"], cat["lon"], cat["m"],
                                 T_START_FIT, T_END, REGION, etas.uniform_density(REGION))


def test_gradient_matches_finite_differences(sim_data):
    theta = etas.to_theta({"mu": 0.2, "K": 0.1, "alpha": 1.0, "c": 0.05, "p": 1.3,
                           "D": 2.0, "q": 1.4, "gamma": 1.1})
    _, grad = etas.log_likelihood(theta, sim_data)
    h = 1e-6
    num = np.array([(etas.log_likelihood(theta + h * e, sim_data, False)
                     - etas.log_likelihood(theta - h * e, sim_data, False)) / (2 * h)
                    for e in np.eye(len(theta))])
    np.testing.assert_allclose(grad, num, rtol=1e-4, atol=1e-3)


def test_loglik_is_highest_near_true_parameters(sim_data):
    ll_true = etas.log_likelihood(etas.to_theta(TRUE), sim_data, False)
    for name, factor in [("K", 2.0), ("K", 0.5), ("p", None), ("alpha", 0.6), ("mu", 1.5)]:
        wrong = dict(TRUE)
        wrong[name] = 1.4 if name == "p" else TRUE[name] * factor
        assert etas.log_likelihood(etas.to_theta(wrong), sim_data, False) < ll_true, name


def test_fit_recovers_parameters(sim_data):
    res = etas.fit(sim_data)
    est = res["params"]
    assert res["converged"], res["message"]
    assert res["loglik"] >= etas.log_likelihood(etas.to_theta(TRUE), sim_data, False)
    assert abs(est["p"] - TRUE["p"]) < 0.1
    assert abs(est["alpha"] - TRUE["alpha"]) < 0.4
    assert abs(est["mu"] / TRUE["mu"] - 1) < 0.2
    assert 0.5 < est["K"] / TRUE["K"] < 2.0
    assert 1.2 < est["q"] < 2.5


def test_future_events_do_not_change_forecast():
    par = dict(TRUE)
    cells = {"lat0": np.array([38.0, 39.0]), "lat1": np.array([39.0, 40.0]),
             "lon0": np.array([30.0, 30.0]), "lon1": np.array([31.0, 31.0])}
    bg = np.array([0.25, 0.25])
    base = {"t": np.array([10.0, 50.0, 95.5]), "lat": np.array([38.5, 39.5, 38.4]),
            "lon": np.array([30.5, 30.5, 30.6]), "m": np.array([1.0, 0.3, 2.0])}
    weeks = np.array([100.0, 107.0])

    def forecast(extra):
        cat = {k: np.concatenate([base[k], np.atleast_1d(extra[k])]) if extra else base[k]
               for k in base}
        return etas.expected_counts(par, cat["t"], cat["lat"], cat["lon"], cat["m"],
                                    weeks, cells, bg)[0]

    ref = forecast(None)
    at_t = forecast({"t": 100.0, "lat": 38.5, "lon": 30.5, "m": 3.0})       # exactly at t
    during = forecast({"t": 102.0, "lat": 39.5, "lon": 30.5, "m": 3.5})     # inside week t
    before = forecast({"t": 99.9, "lat": 38.5, "lon": 30.5, "m": 3.0})      # just before t
    np.testing.assert_array_equal(at_t[0], ref[0])
    np.testing.assert_array_equal(during[0], ref[0])
    assert not np.allclose(at_t[1], ref[1])        # ...but the next week does change
    assert before[0, 0] > 2 * ref[0, 0]            # an earlier event does change week t


def test_kernel_mass_inside_large_rectangle():
    sigma, q = 25.0, 1.6
    r_in, r_out = etas.ray_intervals([39.0], [35.0], 30.0, 48.0, 20.0, 50.0)
    mass = etas.kernel_mass(r_in, r_out, [sigma], q)[0]
    np.testing.assert_allclose(mass, 1 - etas.spatial_survival(etas.R_CUT, sigma, q), rtol=1e-9)
    # A source on the straight border of a half-plane-like rectangle keeps ~half its mass
    r_in, r_out = etas.ray_intervals([39.0], [35.0], 39.0, 48.0, 20.0, 50.0)
    half = etas.kernel_mass(r_in, r_out, [sigma], q)[0]
    np.testing.assert_allclose(half, mass / 2, rtol=1e-6)


def test_omori_kernel_is_normalised_and_smooth_at_p_equal_one():
    c = 0.01
    # p = 1: G(x) = log(1 + x/c) / log(1 + T/c); the series branch must agree with it
    x = np.array([0.1, 10.0, 500.0])
    exact = np.log1p(x / c) / np.log1p(etas.T_CUT / c)
    for p in [1.0, 1 + 5e-5, 1 - 5e-5]:
        np.testing.assert_allclose(etas.omori_cdf(x, c, p), exact, rtol=1e-3)
    # g integrates to 1 over [0, T_CUT] (trapezoid on a log grid)
    t = np.concatenate([[0.0], np.logspace(-6, np.log10(etas.T_CUT), 20000)])
    for p in [0.9, 1.0, 1.3]:
        g = etas.omori_pdf(t, c, p)
        np.testing.assert_allclose(np.sum((g[1:] + g[:-1]) / 2 * np.diff(t)), 1.0, rtol=1e-3)
