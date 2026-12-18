"""Simulation of synthetic earthquake catalogs from the space-time ETAS model of src/etas.py.

Purpose: build an artificial "world" in which the truth is known: earthquakes cluster
exactly as ETAS says and background events (mainshocks) are a pure Poisson process.
Used by 19_synthetic_catalog.py.

Method (branching / cluster representation of ETAS; Zhuang et al. 2004):
  1. Background events: homogeneous Poisson process in time with rate mu (events/day in
     the whole region), positions drawn from the spatial background density u(x, y)
     (etas.BackgroundMap or a uniform density).
  2. Every event of the current generation gets Poisson(k(M)) direct children,
     k(M) = K exp(alpha (M - Mc)) (etas.productivity), with
       time delay  from the Omori-Utsu kernel truncated at etas.T_CUT (inverse CDF),
       distance    from the spatial kernel f(r | M), s(M) = D exp(gamma (M - Mc)),
                   uniform direction (inverse CDF of 1 - (1 + r^2 / s)^(1 - q)),
       magnitude   from a truncated Gutenberg-Richter law (independent of the parent).
     Children of children are generated in the same way until a generation is empty.
  3. Same truncation as the likelihood in etas.py: children farther than etas.R_CUT
     from the parent, outside the region or after t_end are DROPPED AND DO NOT
     REPRODUCE (they are never generated). This matches the fitted model, in which
     events outside the region are not in the catalog and cannot trigger.

Magnitudes: the continuous magnitude is exponential with beta = b ln 10 on
[Mc - dm/2, m_max + dm/2) and is then rounded to the dm grid (0.1 like the real catalog),
so the catalog starts exactly at Mc and the Aki-Utsu b-value (with its dm/2 correction)
is unbiased. Productivity uses the rounded magnitude, as in the fit.

Output of simulate_etas: a DataFrame sorted by time with columns
  t (days since the simulation origin), lat, lon, mag,
  parent (row position of the parent in the same DataFrame, -1 for background events),
  generation (0 = background, 1 = direct aftershock, ...).
"""
import numpy as np
import pandas as pd

import etas


def gr_magnitudes(n, b_value, mc, m_max, dm, rng):
    """n magnitudes from a truncated Gutenberg-Richter law, rounded to the dm grid."""
    beta = b_value * np.log(10)
    lo, hi = mc - dm / 2, m_max + dm / 2
    u = rng.random(n)
    m = lo - np.log(1 - u * (1 - np.exp(-beta * (hi - lo)))) / beta
    if dm > 0:
        m = mc + np.round((m - mc) / dm) * dm
    return np.round(m, 6)


def omori_delays(n, c, p, rng):
    """n time delays (days) from the Omori-Utsu kernel truncated at etas.T_CUT.
    Inverse of G(x) = E(s, log(1 + x/c)) / E(s, log(1 + T_CUT/c)), s = 1 - p."""
    s = 1.0 - p
    l_cut = np.log1p(etas.T_CUT / c)
    u = rng.random(n)
    if abs(s) < 1e-8:
        return c * np.expm1(u * l_cut)
    e_cut = etas._expm1_ratio(s, l_cut)[0]
    return c * np.expm1(np.log1p(s * u * e_cut) / s)


def kernel_distances(sigma, q, rng):
    """Distances (km) from the spatial kernel f(r | M) with scale sigma (one per child)."""
    u = rng.random(len(sigma))
    return np.sqrt(sigma * ((1 - u) ** (1 / (1 - q)) - 1))


def background_sampler(bg_map):
    """Sampler for positions from an etas.BackgroundMap: pixel chosen with probability
    equal to its background mass, then a uniform position inside the pixel."""
    prob = bg_map.mass.ravel() / bg_map.mass.sum()

    def sample(n, rng):
        k = rng.choice(len(prob), size=n, p=prob)
        i, j = np.unravel_index(k, bg_map.mass.shape)
        lat = bg_map.region["lat_min"] + (i + rng.random(n)) * bg_map.res
        lon = bg_map.region["lon_min"] + (j + rng.random(n)) * bg_map.res
        return lat, lon

    return sample


def uniform_sampler(region):
    """Sampler for positions uniform in latitude and longitude (used in tests)."""
    def sample(n, rng):
        return (rng.uniform(region["lat_min"], region["lat_max"], n),
                rng.uniform(region["lon_min"], region["lon_max"], n))
    return sample


def simulate_etas(par, b_value, sampler, region, t_end, seed, mc=3.2, m_max=8.0, dm=0.1):
    """Simulates an ETAS catalog on [0, t_end) days. par: dict with mu, K, alpha, c, p, D,
    q, gamma (as in etas.py); sampler(n, rng) -> (lat, lon) for background events.
    Returns a DataFrame (see module docstring)."""
    rng = np.random.default_rng(seed)
    n_bg = rng.poisson(par["mu"] * t_end)
    lat, lon = sampler(n_bg, rng)
    gen = {"t": rng.random(n_bg) * t_end, "lat": lat, "lon": lon,
           "mag": gr_magnitudes(n_bg, b_value, mc, m_max, dm, rng),
           "parent": np.full(n_bg, -1), "generation": np.zeros(n_bg, int),
           "id": np.arange(n_bg)}
    events, next_id = [gen], n_bg
    while len(gen["t"]):
        n_child = rng.poisson(etas.productivity(gen["mag"] - mc, par["K"], par["alpha"]))
        par_idx = np.repeat(np.arange(len(gen["t"])), n_child)
        n = len(par_idx)
        r = kernel_distances(par["D"] * np.exp(par["gamma"] * (gen["mag"][par_idx] - mc)),
                             par["q"], rng)
        ang = rng.random(n) * 2 * np.pi
        lat0 = gen["lat"][par_idx]
        child = {"t": gen["t"][par_idx] + omori_delays(n, par["c"], par["p"], rng),
                 "lat": lat0 + r * np.sin(ang) / etas.KM_PER_DEG,
                 "lon": gen["lon"][par_idx]
                 + r * np.cos(ang) / (etas.KM_PER_DEG * np.cos(np.radians(lat0))),
                 "mag": gr_magnitudes(n, b_value, mc, m_max, dm, rng),
                 "parent": gen["id"][par_idx],
                 "generation": gen["generation"][par_idx] + 1}
        keep = ((r <= etas.R_CUT) & (child["t"] < t_end)
                & (child["lat"] > region["lat_min"]) & (child["lat"] < region["lat_max"])
                & (child["lon"] > region["lon_min"]) & (child["lon"] < region["lon_max"]))
        gen = {k: v[keep] for k, v in child.items()}
        gen["id"] = next_id + np.arange(keep.sum())
        next_id += keep.sum()
        events.append(gen)

    cat = pd.DataFrame({k: np.concatenate([e[k] for e in events])
                        for k in ("t", "lat", "lon", "mag", "parent", "generation", "id")})
    cat = cat.sort_values("t", kind="stable").reset_index(drop=True)
    pos = pd.Series(np.arange(len(cat)), index=cat["id"].to_numpy())   # id -> row position
    cat["parent"] = np.where(cat.parent >= 0, pos.reindex(cat.parent).fillna(-1).to_numpy(),
                             -1).astype(int)
    return cat.drop(columns="id")
