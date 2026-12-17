"""Space-time ETAS model (Epidemic-Type Aftershock Sequence; Ogata 1988, 1998).

Idea in two sentences: every earthquake raises the rate of future earthquakes nearby
for a while (aftershocks), more so if it is large; on top of that there is a constant
"background" rate of independent earthquakes. The parameters of this rule are fitted
to the catalog by maximum likelihood and then used to forecast the next week.

Conditional intensity (events per day per km^2, events with M >= Mc):

    lambda(t, x, y) = mu * u(x, y) + sum_{t_i < t} k(M_i) * g(t - t_i) * f(r_i | M_i)

  background   mu * u(x, y)    mu = background events per day in the whole region,
                               u  = fixed spatial density (1/km^2, integrates to 1 over
                                    the region): Gaussian-smoothed map of Gardner-Knopoff
                                    mainshocks of the fit period (BackgroundMap)
  productivity k(M) = K * exp(alpha * (M - Mc))       expected number of direct aftershocks
  Omori-Utsu   g(t) = (t + c)^(-p) / Z(c, p)  for 0 < t <= T_CUT (t in days), 0 afterwards;
               Z = integral_0^T_CUT (t + c)^(-p) dt, so g integrates to 1 over the cut-off
               window and K is directly "aftershocks within T_CUT". Any p > 0 is allowed.
  space        f(r | M) = (q - 1) / (pi * s(M)) * (1 + r^2 / s(M))^(-q),
               s(M) = D * exp(gamma * (M - Mc))   (r in km; integrates to 1 over the plane,
               q > 1; larger events have wider aftershock zones)

Eight parameters: mu, K, alpha, c, p, D, q, gamma. They are optimised on a log scale
(log mu, log K, log alpha, log c, log p, log D, log(q - 1), log gamma), so that all
constraints (positivity, q > 1) hold automatically.

Log-likelihood of the events j in the target window [t1, t2) inside the region R:

    logL = sum_j log lambda(t_j, x_j, y_j) - integral_{[t1,t2) x R} lambda dt dx dy

Events before t1 (from the start of the catalog passed in, 2000 in this project) act as
triggers but are not in the first sum. The integral is computed analytically in time
(Omori CDF) and by angular quadrature in space (rays from each event to the region
border, using the radial CDF of f). The likelihood is maximised with L-BFGS-B using an
analytic gradient (checked against finite differences in test_etas.py).

Cut-offs and boundary effects (stated explicitly because they change the meaning of K):
  * Triggering is truncated: an event only triggers within T_CUT = 1000 days and
    R_CUT = 300 km. The SAME truncation is used in the sum and in the integral, so the
    likelihood is exact for the truncated model. The Omori kernel is normalised on
    [0, T_CUT] (not on [0, inf)): with the usual normalisation (p - 1) c^(p-1) (t + c)^-p
    and a time cut-off, the fit ran to the boundary p -> 1, K -> infinity (only the product
    K (p - 1) was identified). The spatial kernel is normalised on the whole plane; the
    part beyond R_CUT is negligible for the fitted parameters.
  * Region border: aftershocks that would fall outside the region are not observed; the
    integral only counts the part of f inside the region (and within R_CUT), so events
    near the border are not penalised for "missing" aftershocks. Events outside the
    region (Greece, Iran, Caucasus, ...) are not in the catalog and cannot trigger: the
    rate near the border is underestimated by the model.
  * Distances use a flat-earth projection centred on the parent event
    (x = dlon * 111.19 km * cos(lat_parent), y = dlat * 111.19 km); error < 2 % at 300 km.
  * The background map u is held fixed during the fit (not re-estimated by stochastic
    declustering), which keeps the model simple and explainable.

Forecast for a cell C and a week [t, t + 7) (only events strictly before t are used):

    N_C = mu * 7 * U(C) + sum_{t_i < t} k(M_i) * [G(t + 7 - t_i) - G(t - t_i)] * F_i(C)

  U(C)   = fraction of the background map in C,  G = Omori CDF (truncated at T_CUT),
  F_i(C) = fraction of event i's spatial kernel inside C (and within R_CUT).
This is a FIRST-ORDER approximation: aftershocks of earthquakes that happen during the
forecast week itself are not simulated. N_C is the expected number of M >= Mc events;
with the Gutenberg-Richter law the expected number of M >= 4 events is
N_4 = N_C * 10^(-b (4 - Mc)) and the forecast probability is P = 1 - exp(-N_4).
"""
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

KM_PER_DEG = 111.19
T_CUT = 1000.0      # days: maximum time over which an event triggers
R_CUT = 300.0       # km:   maximum distance over which an event triggers
N_ANGLES = 180      # rays for the spatial integrals (2 degree steps)
PARAM_NAMES = ["mu", "K", "alpha", "c", "p", "D", "q", "gamma"]


# ----------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------
def to_theta(par: dict) -> np.ndarray:
    """Parameter dict -> unconstrained optimisation vector (log scale)."""
    return np.log([par["mu"], par["K"], par["alpha"], par["c"], par["p"],
                   par["D"], par["q"] - 1.0, par["gamma"]])


def from_theta(theta) -> dict:
    """Optimisation vector -> parameter dict."""
    e = np.exp(np.asarray(theta, float))
    return {"mu": e[0], "K": e[1], "alpha": e[2], "c": e[3], "p": e[4],
            "D": e[5], "q": 1.0 + e[6], "gamma": e[7]}


# Bounds on the log-scale vector (wide; only to keep the optimiser away from overflow)
THETA_BOUNDS = [(-12, 8), (-12, 3), (np.log(0.05), np.log(5.0)), (np.log(1e-5), np.log(10.0)),
                (np.log(0.2), np.log(3.0)), (np.log(0.01), np.log(1e4)),
                (np.log(1e-2), np.log(5.0)), (np.log(0.05), np.log(5.0))]


# ----------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------
def _expm1_ratio(s, y):
    """E(s, y) = (exp(s y) - 1) / s and dE/ds, stable for s -> 0 (then E -> y).
    With y = log(1 + x / c) and s = 1 - p:  integral_0^x (t + c)^-p dt = c^s E(s, y)."""
    y = np.asarray(y, float)
    if abs(s) < 1e-4:
        return (y + s * y ** 2 / 2 + s ** 2 * y ** 3 / 6,
                y ** 2 / 2 + s * y ** 3 / 3 + s ** 2 * y ** 4 / 8)
    e = np.exp(s * y)
    E = (e - 1.0) / s
    return E, (y * e - E) / s


def omori_cdf(x, c, p):
    """G(x): fraction of an event's aftershocks (within T_CUT) that occur before elapsed
    time x; G(T_CUT) = 1."""
    x = np.clip(np.asarray(x, float), 0.0, T_CUT)
    return (_expm1_ratio(1.0 - p, np.log1p(x / c))[0]
            / _expm1_ratio(1.0 - p, np.log1p(T_CUT / c))[0])


def omori_pdf(x, c, p):
    """g(x) = (x + c)^(-p) / Z, Omori-Utsu kernel normalised on [0, T_CUT] (1/day)."""
    z = c ** (1.0 - p) * _expm1_ratio(1.0 - p, np.log1p(T_CUT / c))[0]
    x = np.asarray(x, float)
    return np.where(x <= T_CUT, (x + c) ** (-p) / z, 0.0)


def productivity(m_above_mc, K, alpha):
    """k(M) = K exp(alpha (M - Mc)): expected number of direct aftershocks (M >= Mc)."""
    return K * np.exp(alpha * np.asarray(m_above_mc, float))


def local_offsets(lat0, lon0, lat, lon):
    """Flat-earth offsets (km) of points (lat, lon) from a parent event at (lat0, lon0)."""
    dx = (lon - lon0) * KM_PER_DEG * np.cos(np.radians(lat0))
    dy = (lat - lat0) * KM_PER_DEG
    return dx, dy


def ray_intervals(src_lat, src_lon, lat0, lat1, lon0, lon1, n_angles=N_ANGLES, r_cut=R_CUT):
    """For each source event and each of n_angles directions, the distance interval
    [r_in, r_out] (km) along which the ray from the event lies inside the rectangle
    [lat0, lat1] x [lon0, lon1] and within r_cut. Arrays may broadcast (one rectangle per
    event). Returns r_in, r_out of shape (n, n_angles); empty rays have r_in == r_out."""
    src_lat = np.atleast_1d(np.asarray(src_lat, float))[:, None]
    src_lon = np.atleast_1d(np.asarray(src_lon, float))[:, None]
    bounds = [np.atleast_1d(np.asarray(b, float))[:, None] for b in (lat0, lat1, lon0, lon1)]
    x0, y0 = local_offsets(src_lat, src_lon, bounds[0], bounds[2])
    x1, y1 = local_offsets(src_lat, src_lon, bounds[1], bounds[3])
    ang = (np.arange(n_angles) + 0.5) * (2 * np.pi / n_angles)   # never exactly axis-aligned
    cx, cy = np.cos(ang)[None, :], np.sin(ang)[None, :]
    tx0, tx1 = x0 / cx, x1 / cx            # slab method: where the ray crosses x = x0, x1
    ty0, ty1 = y0 / cy, y1 / cy
    r_in = np.maximum(np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1)), 0.0)
    r_out = np.minimum(np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1)), r_cut)
    r_out = np.maximum(r_out, r_in)
    return r_in, r_out


def spatial_survival(r, sigma, q):
    """Fraction of the spatial kernel f beyond distance r: (1 + r^2 / sigma)^(1 - q)."""
    return (1.0 + r * r / sigma) ** (1.0 - q)


def kernel_mass(r_in, r_out, sigma, q):
    """Fraction of each event's spatial kernel inside the rectangle (angular quadrature
    of the radial CDF). sigma: shape (n,)."""
    s = np.asarray(sigma, float)[:, None]
    return (spatial_survival(r_in, s, q) - spatial_survival(r_out, s, q)).mean(axis=1)


# ----------------------------------------------------------------------------------
# Background map
# ----------------------------------------------------------------------------------
class BackgroundMap:
    """Spatial background density u(x, y): Gardner-Knopoff mainshock epicentres counted on
    a fine grid (res degrees), smoothed with a Gaussian of bandwidth_km, mixed with a small
    uniform floor (so no place has zero background) and normalised to 1 over the region."""

    def __init__(self, lat, lon, region, res=0.05, bandwidth_km=20.0, floor=0.02):
        self.region, self.res = region, res
        self.n_lat = int(round((region["lat_max"] - region["lat_min"]) / res))
        self.n_lon = int(round((region["lon_max"] - region["lon_min"]) / res))
        lat_c = region["lat_min"] + (np.arange(self.n_lat) + 0.5) * res
        # Pixel areas (km^2) on the sphere
        lat_edges = np.radians(region["lat_min"] + np.arange(self.n_lat + 1) * res)
        r_earth = KM_PER_DEG * 180 / np.pi
        band = r_earth ** 2 * np.radians(res) * np.diff(np.sin(lat_edges))
        self.area = np.repeat(band[:, None], self.n_lon, axis=1)
        counts = np.zeros((self.n_lat, self.n_lon))
        i, j = self._index(np.asarray(lat, float), np.asarray(lon, float))
        np.add.at(counts, (i, j), 1.0)
        lat_mid = 0.5 * (region["lat_min"] + region["lat_max"])
        sig_px = (bandwidth_km / (KM_PER_DEG * res),
                  bandwidth_km / (KM_PER_DEG * res * np.cos(np.radians(lat_mid))))
        smooth = gaussian_filter(counts, sig_px, mode="constant")
        smooth = smooth / smooth.sum() if smooth.sum() > 0 else self.area / self.area.sum()
        self.mass = (1 - floor) * smooth + floor * self.area / self.area.sum()
        self.density_grid = self.mass / self.area          # 1/km^2
        self.lat_centers = lat_c

    def _index(self, lat, lon):
        i = np.clip(((lat - self.region["lat_min"]) / self.res).astype(int), 0, self.n_lat - 1)
        j = np.clip(((lon - self.region["lon_min"]) / self.res).astype(int), 0, self.n_lon - 1)
        return i, j

    def density(self, lat, lon):
        """u at the given points (1/km^2)."""
        i, j = self._index(np.asarray(lat, float), np.asarray(lon, float))
        return self.density_grid[i, j]

    def cell_fraction(self, lat0, lat1, lon0, lon1):
        """Fraction of the background in each rectangle (pixel centres inside)."""
        lon_c = self.region["lon_min"] + (np.arange(self.n_lon) + 0.5) * self.res
        out = []
        for a, b, c, d in zip(np.atleast_1d(lat0), np.atleast_1d(lat1),
                              np.atleast_1d(lon0), np.atleast_1d(lon1)):
            ii = (self.lat_centers > a) & (self.lat_centers < b)
            jj = (lon_c > c) & (lon_c < d)
            out.append(self.mass[np.ix_(ii, jj)].sum())
        return np.array(out)


def uniform_density(region):
    """u for a spatially uniform background (used in tests): 1 / area of the region."""
    r_earth = KM_PER_DEG * 180 / np.pi
    area = (r_earth ** 2 * np.radians(region["lon_max"] - region["lon_min"])
            * (np.sin(np.radians(region["lat_max"])) - np.sin(np.radians(region["lat_min"]))))
    return lambda lat, lon: np.full(np.shape(lat), 1.0 / area)


# ----------------------------------------------------------------------------------
# Likelihood
# ----------------------------------------------------------------------------------
def prepare_fit_data(t, lat, lon, m, t1, t2, region, u_fn):
    """Precomputes everything the likelihood needs that does not depend on the parameters.

    t: event times (days), m: magnitude minus Mc; all events must be M >= Mc and inside
    the region. Targets: t1 <= t < t2. Triggers: every event with t < t2 (earlier ones too).
    Returns a dict of arrays."""
    order = np.argsort(t, kind="stable")
    t, lat, lon, m = (np.asarray(a, float)[order] for a in (t, lat, lon, m))
    keep = t < t2
    t, lat, lon, m = t[keep], lat[keep], lon[keep], m[keep]
    tgt = np.flatnonzero(t >= t1)

    src_idx, tgt_idx, dts, r2s = [], [], [], []
    for k, j in enumerate(tgt):
        lo = np.searchsorted(t, t[j] - T_CUT, side="left")
        hi = np.searchsorted(t, t[j], side="left")      # strictly earlier events only
        if hi <= lo:
            continue
        i = np.arange(lo, hi)
        dx, dy = local_offsets(lat[i], lon[i], lat[j], lon[j])
        r2 = dx * dx + dy * dy
        ok = r2 <= R_CUT ** 2
        src_idx.append(i[ok])
        tgt_idx.append(np.full(ok.sum(), k, np.int32))
        dts.append(t[j] - t[i[ok]])
        r2s.append(r2[ok])
    src_idx = np.concatenate(src_idx) if src_idx else np.zeros(0, int)

    # Triggers that contribute to the integral over [t1, t2)
    trig = np.flatnonzero(t >= t1 - T_CUT)
    a = np.maximum(t1 - t[trig], 0.0)                   # elapsed time at window start
    b = np.minimum(t2 - t[trig], T_CUT)                 # elapsed time at window end (cut)
    ok = b > a
    trig, a, b = trig[ok], a[ok], b[ok]
    _, r_out = ray_intervals(lat[trig], lon[trig], region["lat_min"], region["lat_max"],
                             region["lon_min"], region["lon_max"])

    return {
        "n_targets": len(tgt), "n_triggers": len(trig), "T": t2 - t1,
        "u": u_fn(lat[tgt], lon[tgt]),
        "pair_tgt": np.concatenate(tgt_idx) if tgt_idx else np.zeros(0, np.int32),
        "pair_dt": np.concatenate(dts) if dts else np.zeros(0),
        "pair_r2": np.concatenate(r2s) if r2s else np.zeros(0),
        "pair_m": m[src_idx],
        "int_m": m[trig], "int_a": a, "int_b": b, "int_rout": r_out.astype(np.float32),
    }


def log_likelihood(theta, d, with_grad=True):
    """ETAS log-likelihood (and its gradient w.r.t. the log-scale vector theta)."""
    P = from_theta(theta)
    mu, K, alpha, c, p, D, q, gamma = (P[k] for k in PARAM_NAMES)

    # --- sum over target events of log lambda ---
    m, dt, r2 = d["pair_m"], d["pair_dt"], d["pair_r2"]
    sp = 1.0 - p
    LT = np.log1p(T_CUT / c)
    ET, ET_s = _expm1_ratio(sp, LT)          # Z = c^(1-p) * ET
    L1 = np.log(dt + c)
    s = r2 / (D * np.exp(gamma * m))
    L2 = np.log1p(s)
    log_phi = (np.log(K) + (alpha - gamma) * m - p * L1 - sp * np.log(c) - np.log(ET)
               + np.log(q - 1) - np.log(np.pi) - np.log(D) - q * L2)
    phi = np.exp(log_phi)
    lam = mu * d["u"] + np.bincount(d["pair_tgt"], phi, minlength=d["n_targets"])
    ll = np.sum(np.log(lam))

    # --- integral of lambda over [t1, t2) x region ---
    mi, a, b = d["int_m"], d["int_a"], d["int_b"]
    kk = productivity(mi, K, alpha)
    la, lb = np.log1p(a / c), np.log1p(b / c)
    Ea, Ea_s = _expm1_ratio(sp, la)
    Eb, Eb_s = _expm1_ratio(sp, lb)
    G = (Eb - Ea) / ET                        # G(b) - G(a)
    sig_i = D * np.exp(gamma * mi)
    R2 = d["int_rout"].astype(float) ** 2 / sig_i[:, None]
    V = (1.0 + R2) ** (1.0 - q)
    F = 1.0 - V.mean(axis=1)
    ll -= mu * d["T"] + np.sum(kk * G * F)
    if not with_grad:
        return ll

    # --- gradient (d/d theta_k, theta = log-scale parameters) ---
    w = phi / lam[d["pair_tgt"]]
    dlogET_dlogc = -np.exp(sp * LT) * (T_CUT / (T_CUT + c)) / ET
    sw = s / (1 + s)
    g_sum = np.array([
        np.sum(mu * d["u"] / lam),                       # log mu
        np.sum(w),                                       # log K
        alpha * np.sum(w * m),                           # log alpha
        np.sum(w * (-p * c / (dt + c) - sp - dlogET_dlogc)),   # log c
        p * np.sum(w * (np.log(c) - L1 + ET_s / ET)),          # log p
        np.sum(w * (q * sw - 1)),                        # log D
        np.sum(w * (1 - (q - 1) * L2)),                  # log(q-1)
        gamma * np.sum(w * m * (q * sw - 1)),            # log gamma
    ])
    dE_dlogc = lambda l, x: -np.exp(sp * l) * x / (x + c)   # d E(s, log(1 + x/c)) / d log c
    dG_dlogc = (dE_dlogc(lb, b) - dE_dlogc(la, a)) / ET - G * dlogET_dlogc
    dG_dlogp = -p * ((Eb_s - Ea_s) / ET - G * ET_s / ET)
    dF_dlogsig = -((q - 1) * R2 * (1.0 + R2) ** (-q)).mean(axis=1)
    dF_dlogq = (q - 1) * (np.log1p(R2) * V).mean(axis=1)
    base = kk * G * F
    g_int = np.array([
        mu * d["T"],
        np.sum(base),
        alpha * np.sum(base * mi),
        np.sum(kk * dG_dlogc * F),
        np.sum(kk * dG_dlogp * F),
        np.sum(kk * G * dF_dlogsig),
        np.sum(kk * G * dF_dlogq),
        gamma * np.sum(kk * G * dF_dlogsig * mi),
    ])
    return ll, g_sum - g_int


DEFAULT_START = {"mu": None, "K": 0.1, "alpha": 1.5, "c": 0.01, "p": 1.1,
                 "D": 5.0, "q": 1.5, "gamma": 1.0}


def fit(d, start=None, maxiter=500):
    """Maximum-likelihood fit (L-BFGS-B, analytic gradient). Returns a result dict with
    the parameters, log-likelihood, run time and optimiser status."""
    start = dict(DEFAULT_START if start is None else start)
    if start["mu"] is None:
        start["mu"] = 0.5 * d["n_targets"] / d["T"]
    n = d["n_targets"]

    def objective(theta):
        ll, g = log_likelihood(theta, d)
        return -ll / n, -g / n

    t0 = time.time()
    res = minimize(objective, to_theta(start), jac=True, method="L-BFGS-B",
                   bounds=THETA_BOUNDS, options={"maxiter": maxiter})
    return {"params": from_theta(res.x), "theta": res.x, "loglik": -res.fun * n,
            "converged": bool(res.success), "message": str(res.message),
            "n_iter": int(res.nit), "n_eval": int(res.nfev),
            "seconds": time.time() - t0}


def branching_ratio(par, b_value):
    """Mean number of direct aftershocks per event (within T_CUT) for a
    Gutenberg-Richter magnitude distribution: n = K * beta / (beta - alpha),
    beta = b ln 10 (infinite if alpha >= beta)."""
    beta = b_value * np.log(10)
    return par["K"] * beta / (beta - par["alpha"]) if par["alpha"] < beta else np.inf


# ----------------------------------------------------------------------------------
# Forecasts
# ----------------------------------------------------------------------------------
def expected_counts(par, t, lat, lon, m, week_starts, cells, bg_fraction, horizon=7.0):
    """Expected number of M >= Mc events in each cell during [t_w, t_w + horizon) for each
    week start t_w, using only events with t_i < t_w (first-order ETAS forecast).

    cells: dict of arrays lat0, lat1, lon0, lon1 (one entry per cell).
    bg_fraction: fraction U(C) of the background map in each cell.
    Returns (total, background) arrays of shape (n_weeks, n_cells)."""
    t, lat, lon, m = (np.asarray(a, float) for a in (t, lat, lon, m))
    weeks = np.asarray(week_starts, float)
    sel = (t < weeks.max()) & (t >= weeks.min() - T_CUT)
    t, lat, lon, m = t[sel], lat[sel], lon[sel], m[sel]
    n_cells = len(cells["lat0"])

    # Spatial part: F_i(C), only for (event, cell) pairs closer than R_CUT + cell size
    frac = np.zeros((len(t), n_cells))
    sigma = par["D"] * np.exp(par["gamma"] * m)
    c_lat = 0.5 * (cells["lat0"] + cells["lat1"])
    c_lon = 0.5 * (cells["lon0"] + cells["lon1"])
    half_diag = np.max(np.hypot((cells["lat1"] - cells["lat0"]) * KM_PER_DEG,
                                (cells["lon1"] - cells["lon0"]) * KM_PER_DEG)) / 2
    for k in range(n_cells):
        dx, dy = local_offsets(lat, lon, c_lat[k], c_lon[k])
        near = np.flatnonzero(np.hypot(dx, dy) <= R_CUT + half_diag)
        for chunk in np.array_split(near, max(1, len(near) // 20000)):
            if len(chunk) == 0:
                continue
            r_in, r_out = ray_intervals(lat[chunk], lon[chunk], cells["lat0"][k],
                                        cells["lat1"][k], cells["lon0"][k], cells["lon1"][k])
            frac[chunk, k] = kernel_mass(r_in, r_out, sigma[chunk], par["q"])

    # Temporal part: k(M_i) * [G(b) - G(a)] for every (week, event)
    elapsed = weeks[:, None] - t[None, :]                 # > 0 only for earlier events
    a = np.clip(elapsed, 0.0, T_CUT)
    b = np.clip(elapsed + horizon, 0.0, T_CUT)
    w = np.where(elapsed > 0, omori_cdf(b, par["c"], par["p"])
                 - omori_cdf(a, par["c"], par["p"]), 0.0)
    w *= productivity(m, par["K"], par["alpha"])[None, :]
    background = np.broadcast_to(par["mu"] * horizon * np.asarray(bg_fraction)[None, :],
                                 (len(weeks), n_cells))
    return background + w @ frac, np.array(background)


def b_value_aki(mags, mc, dm=0.1):
    """Aki (1965) maximum-likelihood b-value with Utsu's correction for binned magnitudes."""
    mags = np.asarray(mags, float)
    return np.log10(np.e) / (mags.mean() - (mc - dm / 2))


def probability_above(n_mc, b_value, mc, target_mag):
    """P(at least one event with M >= target_mag) = 1 - exp(-N_mc * 10^(-b (target - Mc)))."""
    return 1.0 - np.exp(-np.asarray(n_mc) * 10 ** (-b_value * (target_mag - mc)))
