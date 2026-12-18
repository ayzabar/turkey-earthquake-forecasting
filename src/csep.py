"""CSEP consistency and comparison tests, adapted to Bernoulli cell-week forecasts.

Purpose:
  The Collaboratory for the Study of Earthquake Predictability (CSEP) checks every
  forecast with a fixed set of tests (Schorlemmer et al. 2007; Zechar, Gerstenberger &
  Rhoades 2010; Rhoades et al. 2011). CSEP forecasts are Poisson rates per space-magnitude
  bin; ours are probabilities P(at least one M >= 4 event) per cell-week, so every test
  below is written for a set of independent Bernoulli variables. Each docstring says what
  was changed with respect to the Poisson original.

  n_test      Is the observed NUMBER of positive cell-weeks consistent with the forecast?
  l_test      Is the observed joint LIKELIHOOD consistent with the forecast?
  s_test      Is the observed SPATIAL distribution consistent with the forecast?
              (s_test_bernoulli: exact Bernoulli version, used as a check)
  t_w_test    Is forecast A more informative than forecast B? (paired T- and W-test)

Inputs:  numpy arrays (outcomes y in {0, 1}, forecast probabilities p, cell ids).
Outputs: dicts of numbers; nothing is read from or written to disk.

Common assumption (stated once here): all tests treat the cell-weeks as independent
Bernoulli trials given the forecast. Real seismicity is clustered (aftershocks), so the
observed counts vary more than a sum of independent Bernoullis would; this makes the
consistency tests strict (more rejections) and the T/W-tests over-confident.
"""
import numpy as np
from scipy import special, stats

from metrics_extra import P_CLIP

ALPHA = 0.025  # one-sided critical level used by CSEP for every quantile score


# --------------------------------------------------------------------------- helpers
def _clip(p):
    return np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)


def poisson_binomial_pmf(p, max_k: int | None = None) -> np.ndarray:
    """Exact distribution of N = sum of independent Bernoulli(p_i) (Poisson-binomial).

    Dynamic programming: after adding trial i, P(N = k) = P_old(k) (1 - p_i) + P_old(k - 1) p_i.
    p may be 1-D (one forecast set) or 2-D (one set per row, e.g. one row per week); the
    sum is over the LAST axis. The support is cut at max_k (default: mean + 15 sd + 50,
    which loses less than 1e-40 of probability); the returned array has length max_k + 1
    on the last axis, and its total mass is 1 up to that negligible cut.
    """
    p = np.asarray(p, float)
    batch_shape, n = p.shape[:-1], p.shape[-1]
    if max_k is None:
        mu = p.sum(-1).max() if p.size else 0.0
        sd = np.sqrt((p * (1 - p)).sum(-1).max()) if p.size else 0.0
        max_k = int(np.ceil(mu + 15 * sd + 50))
    max_k = int(min(max_k, n))
    pmf = np.zeros(batch_shape + (max_k + 1,))
    pmf[..., 0] = 1.0
    for i in range(n):
        pi = p[..., i][..., None]
        top = min(i + 1, max_k)  # highest reachable count after this trial (within the cut)
        new_tail = pmf[..., :top] * pi
        pmf[..., :top + 1] *= (1 - pi)
        pmf[..., 1:top + 1] += new_tail
    return pmf


def _pmf_tails(pmf, k):
    """P(N >= k) and P(N <= k), summed directly from the pmf (accurate in the tails)."""
    k = int(k)
    upper = float(pmf[k:].sum()) if k < len(pmf) else 0.0
    lower = float(pmf[:k + 1].sum()) if k >= 0 else 0.0
    return min(upper, 1.0), min(lower, 1.0)


def pmf_quantile(pmf, q: float) -> int:
    """Smallest k with P(N <= k) >= q."""
    return int(np.searchsorted(np.cumsum(pmf), q - 1e-12))


def _bernoulli_ll(y, p):
    p = _clip(p)
    y = np.asarray(y, float)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


# --------------------------------------------------------------------------- N-test
def n_test(y, p, alpha: float = ALPHA) -> dict:
    """N-test (number test, Zechar et al. 2010).

    Plain words: the forecast implies a distribution for the number of positive cell-weeks;
    if the observed number lies in its extreme 2.5 % on either side, the forecast predicted
    too many or too few events. Adaptation: N is a sum of Bernoullis (exact Poisson-binomial
    distribution) instead of a Poisson variable.

    Returns n_obs, n_exp, the central 95 % forecast interval [n_low, n_high],
    delta1 = P(N >= n_obs) (small -> observed too many, forecast too low),
    delta2 = P(N <= n_obs) (small -> observed too few, forecast too high),
    and verdict 'pass' / 'too_many' / 'too_few'.
    """
    y = np.asarray(y)
    p = np.asarray(p, float)
    n_obs = int(y.sum())
    mu = p.sum()
    sd = np.sqrt((p * (1 - p)).sum())
    pmf = poisson_binomial_pmf(p, max_k=int(np.ceil(max(mu + 15 * sd + 50, n_obs + 2))))
    delta1, delta2 = _pmf_tails(pmf, n_obs)
    verdict = "too_many" if delta1 < alpha else "too_few" if delta2 < alpha else "pass"
    return {"n_obs": n_obs, "n_exp": float(mu),
            "n_low": pmf_quantile(pmf, alpha), "n_high": pmf_quantile(pmf, 1 - alpha),
            "delta1": delta1, "delta2": delta2, "n_verdict": verdict}


def n_test_batch(y, p, alpha: float = ALPHA) -> dict:
    """N-test for many forecast sets at once (one row of y and p per set, e.g. per week).

    Besides delta1 / delta2 per row, it returns the probability that the test rejects
    when the forecast is TRUE (size_too_many, size_too_few): with small discrete counts
    the real false-alarm rate is below the nominal 2.5 % per side, so the observed
    rejection rate must be compared with this model-implied rate, not only with 2.5 %.
    """
    y = np.asarray(y)
    p = np.asarray(p, float)
    pmf = poisson_binomial_pmf(p)
    n_obs = y.sum(-1).astype(int)
    if n_obs.max() >= pmf.shape[-1]:  # extend the support if an observation lies beyond it
        pmf = poisson_binomial_pmf(p, max_k=int(n_obs.max()) + 2)
    cdf = np.cumsum(pmf, -1)
    sf = np.cumsum(pmf[..., ::-1], -1)[..., ::-1]  # sf[k] = P(N >= k)
    rows = np.arange(len(n_obs))
    delta1, delta2 = sf[rows, n_obs], cdf[rows, n_obs]
    size_many = np.where(sf < alpha, pmf, 0).sum(-1)   # P_model(delta1(N) < alpha)
    size_few = np.where(cdf < alpha, pmf, 0).sum(-1)   # P_model(delta2(N) < alpha)
    return {"n_obs": n_obs, "n_exp": p.sum(-1),
            "n_low": np.array([pmf_quantile(r, alpha) for r in pmf]),
            "n_high": np.array([pmf_quantile(r, 1 - alpha) for r in pmf]),
            "delta1": delta1, "delta2": delta2,
            "size_too_many": size_many, "size_too_few": size_few}


# --------------------------------------------------------------------------- L-test
def _simulated_ll(p, n_sim, rng, chunk=200):
    """Joint log-likelihood of n_sim outcome sets drawn from the forecast itself.
    Uses LL(y) = sum log(1 - p) + sum_i y_i logit(p_i), so only y @ logit(p) is simulated.
    p may be 1-D (returns n_sim values) or 2-D (returns an array n_sim x rows)."""
    p = _clip(p)
    base = np.log1p(-p).sum(-1)
    logit = np.log(p) - np.log1p(-p)
    out = []
    for start in range(0, n_sim, chunk):
        m = min(chunk, n_sim - start)
        ysim = rng.random((m,) + p.shape) < p
        out.append(base + (ysim * logit).sum(-1))
    return np.concatenate(out, axis=0)


def l_test(y, p, n_sim: int = 2000, seed: int = 0, alpha: float = ALPHA) -> dict:
    """L-test (likelihood test, Schorlemmer et al. 2007).

    Plain words: we draw many fake outcome sets from the forecast itself and compute their
    likelihood; if the real outcomes are less likely than 97.5 % of the fake ones, the
    forecast is rejected. gamma = share of simulated log-likelihoods <= observed (one-sided).
    Adaptation: Bernoulli instead of Poisson likelihood. Known CSEP caveat: the L-test is
    partly driven by the total count (Werner et al. 2011 introduced a conditional L-test),
    so it should be read together with the N- and S-tests.
    """
    rng = np.random.default_rng(seed)
    ll_obs = _bernoulli_ll(y, p)
    ll_sim = _simulated_ll(np.asarray(p, float), n_sim, rng)
    gamma = float(np.mean(ll_sim <= ll_obs))
    return {"ll_obs": ll_obs, "ll_sim_mean": float(ll_sim.mean()), "gamma": gamma,
            "l_verdict": "reject" if gamma < alpha else "pass"}


def l_test_batch(y, p, n_sim: int = 1000, seed: int = 0, alpha: float = ALPHA) -> np.ndarray:
    """gamma of the L-test for every row of 2-D arrays y, p (e.g. one row per week)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    p = _clip(p)
    ll_obs = (y * np.log(p) + (1 - y) * np.log1p(-p)).sum(-1)
    ll_sim = _simulated_ll(p, n_sim, rng, chunk=50)  # (n_sim, rows)
    return (ll_sim <= ll_obs).mean(0)


# --------------------------------------------------------------------------- S-test
def _poisson_ll(counts, rates):
    """Poisson joint log-likelihood sum_c [-lambda_c + n_c log lambda_c - log n_c!];
    counts may carry leading simulation axes."""
    return (-rates + counts * np.log(rates) - special.gammaln(counts + 1)).sum(-1)


def s_test_counts(counts, weights, n_sim: int = 10000, seed: int = 0,
                  alpha: float = ALPHA) -> dict:
    """S-test on per-cell counts (see s_test). weights: forecast mass per cell (any scale)."""
    counts = np.asarray(counts, float)
    weights = np.maximum(np.asarray(weights, float), 1e-300)
    n_obs = int(counts.sum())
    if n_obs == 0:  # no event: the spatial test is undefined
        return {"s_ll_obs": np.nan, "zeta": np.nan, "s_verdict": "n/a"}
    share = weights / weights.sum()
    rates = n_obs * share  # forecast normalised to the observed total (CSEP convention)
    rng = np.random.default_rng(seed)
    sim = rng.multinomial(n_obs, share, size=n_sim)
    ll_obs = float(_poisson_ll(counts, rates))
    ll_sim = _poisson_ll(sim, rates)
    zeta = float(np.mean(ll_sim <= ll_obs))
    return {"s_ll_obs": ll_obs, "zeta": zeta, "s_verdict": "reject" if zeta < alpha else "pass"}


def s_test(y, p, cells, n_sim: int = 10000, seed: int = 0, alpha: float = ALPHA) -> dict:
    """S-test (spatial test, Zechar et al. 2010).

    Plain words: we keep the observed total fixed and only ask WHERE the positive
    cell-weeks fell; fake maps are made by throwing the same number of events into cells
    with probability proportional to the forecast, and if the real map is less likely than
    97.5 % of the fake maps, the spatial pattern of the forecast is rejected (zeta < 0.025).
    Adaptation: per cell we add up the positive cell-weeks (observed) and the forecast
    probabilities (expected) over the evaluated weeks, and then apply the Poisson-based CSEP
    S-test unchanged to these per-cell totals. Caveat: a cell can have at most one positive
    per week, so its real count varies less than the multinomial assumes when its weekly
    probabilities are large (aftershock weeks); s_test_bernoulli is the exact Bernoulli
    version and is reported next to this one as a check.
    """
    counts, codes, n_cells = _cell_counts(y, cells)
    weights = np.bincount(codes, weights=np.asarray(p, float), minlength=n_cells)
    return s_test_counts(counts, weights, n_sim=n_sim, seed=seed, alpha=alpha)


def _cell_counts(y, cells):
    """Observed positives per cell and the cell index of every row."""
    codes = np.unique(np.asarray(cells), return_inverse=True)[1]
    n_cells = int(codes.max()) + 1
    return np.bincount(codes, weights=np.asarray(y, float), minlength=n_cells), codes, n_cells


def sample_conditional_counts(pmf, total: int, n_sim: int, rng):
    """Draws n_sim vectors of per-cell counts from independent cells with count
    distributions pmf[c] (rows of a 2-D array), conditional on the counts summing to
    `total`. Exact sequential method: the count of cell c is drawn from
    P(n_c = j) * P(cells c+1.. sum to k - j), k = what is still left to place.
    Returns an (n_sim, cells) integer array, or None if the total is impossible."""
    n_cells, width = pmf.shape
    tail = np.zeros((n_cells + 1, total + 1))  # tail[c] = pmf of the sum of cells c..end
    tail[n_cells, 0] = 1.0
    for c in range(n_cells - 1, -1, -1):
        conv = np.convolve(pmf[c], tail[c + 1])[:total + 1]
        tail[c] = conv / max(conv.sum(), 1e-300)  # rescaling a row does not change the draws
    if tail[0, total] <= 0:
        return None
    left = np.full(n_sim, total)
    out = np.zeros((n_sim, n_cells), int)
    j = np.arange(min(width, total + 1))
    for c in range(n_cells):
        k_rest = left[:, None] - j[None, :]
        w = np.where(k_rest >= 0, pmf[c, j][None, :] * tail[c + 1][np.clip(k_rest, 0, total)], 0.0)
        cum = np.cumsum(w, 1)
        out[:, c] = (cum < rng.random(n_sim)[:, None] * cum[:, -1:]).sum(1)
        left -= out[:, c]
    return out


def s_test_bernoulli(y, p, cells, n_sim: int = 5000, seed: int = 0,
                     alpha: float = ALPHA) -> dict:
    """Exact Bernoulli version of the S-test (our own adaptation, used as a check of s_test).

    Plain words: fake outcomes are drawn from the forecast's own independent Bernoulli
    trials, keeping only outcome sets whose total equals the observed total; the score of
    a map is sum over cells of log P(count of that cell), with the cell's exact
    Poisson-binomial distribution. zeta = share of fake maps scoring <= the real map.
    Conditioning independent Bernoullis on their total is the same as shifting all
    logits by one constant, i.e. the Bernoulli analogue of CSEP's "normalise the rates to
    N_obs". The conditional draw is exact: cells are visited one by one and the count of a
    cell is drawn from P(n_c = j) * P(rest of the cells sum to k - j).
    """
    p = _clip(p)
    counts, codes, n_cells = _cell_counts(y, cells)
    counts = counts.astype(int)
    n_obs = int(counts.sum())
    if n_obs == 0:
        return {"zeta_bern": np.nan, "s_bern_verdict": "n/a"}
    # per-cell Poisson-binomial pmf (cells x weeks matrix, padded with zero probabilities)
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=n_cells)
    mat = np.zeros((n_cells, sizes.max()))
    pos = np.arange(len(codes)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    mat[codes[order], pos] = p[order]
    pmf = poisson_binomial_pmf(mat, max_k=sizes.max())  # (cells, max weeks + 1)
    log_pmf = np.log(np.maximum(pmf, 1e-300))
    sim = sample_conditional_counts(pmf, n_obs, n_sim, np.random.default_rng(seed))
    if sim is None:  # the forecast gives the observed total zero probability
        return {"zeta_bern": 0.0, "s_bern_verdict": "reject"}
    score = log_pmf[np.arange(n_cells), sim].sum(1)
    ll_obs = float(log_pmf[np.arange(n_cells), counts].sum())
    zeta = float(np.mean(score <= ll_obs))
    return {"zeta_bern": zeta, "s_bern_verdict": "reject" if zeta < alpha else "pass"}


def s_test_batch(y, p, n_sim: int = 2000, seed: int = 0) -> np.ndarray:
    """zeta of the S-test for every row of 2-D arrays (rows = weeks, columns = cells).
    Rows without any positive cell get NaN."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return np.array([s_test_counts(y[i], p[i], n_sim=n_sim, seed=seed + i)["zeta"]
                     for i in range(len(y))])


# --------------------------------------------------------------------------- T- and W-test
def t_w_test(y, p_a, p_b) -> dict:
    """T-test and W-test for comparing two forecasts (Rhoades et al. 2011).

    Plain words: for every positive cell-week we ask how many times more likely forecast A
    made it than forecast B; the average of these log-ratios, corrected for how many events
    each forecast expected in total, is the information gain per event, and a paired t-test
    (T) or Wilcoxon signed-rank test (W, median instead of mean) says whether it differs from 0.

    Adaptation to Bernoulli: the joint log-likelihood difference splits exactly into
        LL_A - LL_B = sum_{positive rows} X_i + C,
        X_i = logit p_A(i) - logit p_B(i),   C = sum_{all rows} [log(1 - p_A) - log(1 - p_B)],
    and the information gain per event is I = mean(X_i) + C / N. For small p,
    logit p ~ log p and -log(1 - p) ~ p, so this is Rhoades' formula
    I = mean(log lambda_A - log lambda_B) - (N_A - N_B) / N. I equals the
    ig_per_event of metrics_extra.information_gain. As in Rhoades et al., C is treated as
    a fixed constant and the X_i as independent, identically distributed draws.
    Caveat: aftershock clustering makes the X_i of neighbouring cell-weeks correlated, so the
    t-test standard error is too small and p-values too optimistic; this is why the project
    also reports a block bootstrap (metrics_extra.block_bootstrap).

    Returns I in nats and bits, its standard error, t statistic, two-sided and one-sided
    (H1: A better) p-values of the T-test, and the two-sided W-test p-value.
    """
    y = np.asarray(y).astype(bool)
    pa, pb = _clip(p_a), _clip(p_b)
    n = int(y.sum())
    x = (np.log(pa[y]) - np.log1p(-pa[y])) - (np.log(pb[y]) - np.log1p(-pb[y]))
    c = float(np.sum(np.log1p(-pa) - np.log1p(-pb)))
    gain = float(x.mean() + c / n)
    sd = float(x.std(ddof=1)) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    if se > 0:
        t = gain / se
        p_two = float(2 * stats.t.sf(abs(t), df=n - 1))
        p_one = float(stats.t.sf(t, df=n - 1))
    else:  # identical forecasts on the positive rows
        t = 0.0 if gain == 0 else np.sign(gain) * np.inf
        p_two = 1.0 if gain == 0 else 0.0
        p_one = 0.5 if gain == 0 else float(gain < 0)
    d = x + c / n
    if np.allclose(d, 0):
        w_p = 1.0
    else:
        w_p = float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    return {"n_events": n, "ig_per_event_nats": gain, "ig_per_event_bits": gain / np.log(2),
            "se_bits": se / np.log(2), "t_stat": float(t), "t_p_two_sided": p_two,
            "t_p_one_sided": p_one, "median_gain_bits": float(np.median(d)) / np.log(2),
            "w_p_two_sided": w_p}
