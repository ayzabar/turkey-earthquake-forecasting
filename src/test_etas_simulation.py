"""Tests for the ETAS catalog simulation (src/etas_simulation.py).

  1. With zero productivity (branching ratio 0) only background events are produced and
     their number is consistent with Poisson(mu * T).
  2. The same seed gives the same catalog; a different seed gives a different one.
  3. The Aki-Utsu b-value of the simulated magnitudes recovers the b used.
  4. Parent links are consistent: every aftershock comes after its parent, one
     generation later, within etas.R_CUT.

Run (from src/):  ../.venv/bin/python -m pytest test_etas_simulation.py -q
"""
import numpy as np

import etas
from etas_simulation import simulate_etas, uniform_sampler

REGION = {"lat_min": 36.0, "lat_max": 42.0, "lon_min": 26.0, "lon_max": 44.0}
PAR = {"mu": 1.0, "K": 0.4, "alpha": 1.2, "c": 0.006, "p": 0.97, "D": 9.3, "q": 1.86,
       "gamma": 0.5}
B_VALUE, T_END = 1.24, 3000.0


def sim(par=PAR, seed=1, t_end=T_END):
    return simulate_etas(par, B_VALUE, uniform_sampler(REGION), REGION, t_end, seed)


def test_zero_branching_gives_only_background():
    cat = sim(dict(PAR, K=0.0))
    assert (cat.parent == -1).all() and (cat.generation == 0).all()
    expected = PAR["mu"] * T_END
    assert abs(len(cat) - expected) < 5 * np.sqrt(expected)
    assert cat.t.between(0, T_END).all()


def test_same_seed_is_reproducible():
    a, b = sim(seed=7), sim(seed=7)
    assert a.equals(b)
    assert not a.equals(sim(seed=8))


def test_b_value_is_recovered():
    cat = sim(dict(PAR, mu=20.0, K=0.0))          # ~60,000 independent magnitudes
    assert cat.mag.min() >= 3.2 - 1e-9 and cat.mag.max() <= 8.0 + 1e-9
    b_hat = etas.b_value_aki(cat.mag, 3.2)
    assert abs(b_hat - B_VALUE) < 0.03


def test_parent_links_are_consistent():
    cat = sim()
    child = cat[cat.parent >= 0]
    assert len(child) > 0.3 * len(cat)             # clustering really happens
    parent = cat.loc[child.parent.to_numpy()]
    assert (child.t.to_numpy() > parent.t.to_numpy()).all()
    assert (child.generation.to_numpy() == parent.generation.to_numpy() + 1).all()
    dx, dy = etas.local_offsets(parent.lat.to_numpy(), parent.lon.to_numpy(),
                                child.lat.to_numpy(), child.lon.to_numpy())
    assert (np.hypot(dx, dy) <= etas.R_CUT + 1e-6).all()
