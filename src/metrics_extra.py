"""Extra evaluation metrics: Molchan diagram, information gain and block bootstrap.

Purpose:
  Goes beyond the Brier skill score of evaluation.py so that we can answer
  "is the difference between two forecasts real, or just luck?" with numbers.

  molchan_curve / molchan_area_skill
      Molchan (1990) error diagram. The forecast is turned into an alarm by a
      threshold; lowering the threshold switches on more alarms. For every threshold:
        tau = fraction of the space-time (cell-weeks) under alarm
        nu  = fraction of events (positive rows) that were missed
      A random forecast lies on the diagonal nu = 1 - tau; a good one bends towards
      (0, 0). Area skill score ASS = 1 - (area under the curve): 0.5 = random, 1 = perfect.
      Optionally tau can be weighted by the climatology forecast ("how much of the
      expected seismicity is under alarm"); then climatology itself lies on the diagonal.
      Note: with unweighted tau, ASS = (1 - pi) * ROC_AUC + pi / 2 (pi = event rate),
      so for rare events it carries almost the same information as ROC-AUC.

  information_gain
      Bernoulli log-likelihood difference between a forecast and the reference
      (climatology), divided by the number of events: "how many bits of information
      per earthquake did we gain over climatology". Probability gain G = exp(IG in nats)
      (Kagan & Knopoff 1977; Helmstetter et al. 2006 use the same idea).

  block_bootstrap
      Confidence intervals and paired differences by resampling blocks of weeks.

Inputs:  numpy arrays of 0/1 outcomes y and forecast probabilities p.
Outputs: numbers, curves (numpy arrays) and pandas DataFrames; nothing is written to disk.
"""
import numpy as np
import pandas as pd

from config import SEED

P_CLIP = 1e-6  # forecasts are clipped to [P_CLIP, 1 - P_CLIP] before taking logs


# --------------------------------------------------------------------------- helpers
def _rank_groups(p):
    """Order of the rows by decreasing forecast and the start index of each group of
    tied forecasts (one threshold per distinct forecast value)."""
    p = np.asarray(p, float)
    order = np.argsort(-p, kind="mergesort")
    ps = p[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    return order, starts


def _cumulative(values, order, starts):
    """Cumulative sum of `values` over the thresholds (highest forecast first)."""
    return np.cumsum(np.add.reduceat(np.asarray(values, float)[order], starts))


def _ranking_metrics(y, w, order, starts):
    """ROC-AUC, average precision (PR-AUC) and unweighted Molchan area skill score of
    one forecast with row weights w (w = 1 for the plain metrics; bootstrap counts in
    the bootstrap). `order, starts` come from _rank_groups(p), so the sort is done once."""
    tp = _cumulative(w * y, order, starts)
    fp = _cumulative(w * (1 - y), order, starts)
    tpr = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    roc = np.trapezoid(tpr, fpr)
    alarmed = tp + fp
    precision = np.divide(tp, alarmed, out=np.zeros_like(tp), where=alarmed > 0)
    ap = float(np.sum(np.diff(tpr) * precision))
    tau = np.r_[0.0, alarmed / alarmed[-1]]
    ass = 1.0 - np.trapezoid(1.0 - tpr, tau)
    return float(roc), ap, float(ass)


def _log_lik(y, p):
    """Bernoulli log-likelihood of every row, in nats."""
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    y = np.asarray(y, float)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


# --------------------------------------------------------------------------- Molchan
def molchan_curve(y, p, tau_weights=None):
    """Molchan diagram points (tau, nu), from (0, 1) (no alarm) to (1, 0) (alarm everywhere).

    y:           0/1 outcome per row (a positive row counts as one event)
    p:           forecast probability per row (higher = alarm switched on earlier)
    tau_weights: None -> tau is the fraction of rows under alarm (main version);
                 array -> tau is the share of sum(tau_weights) under alarm, e.g. the
                 climatology forecast ("fraction of expected seismicity under alarm").
    """
    y = np.asarray(y, float)
    order, starts = _rank_groups(p)
    hits = _cumulative(y, order, starts)
    space = _cumulative(np.ones_like(y) if tau_weights is None else tau_weights, order, starts)
    tau = np.r_[0.0, space / space[-1]]
    nu = np.r_[1.0, 1.0 - hits / hits[-1]]
    return tau, nu


def molchan_area_skill(y, p, tau_weights=None) -> float:
    """Area skill score = 1 - area under the Molchan curve (0.5 random, 1 perfect).
    Tied forecasts are joined by a straight line (= random order among ties)."""
    tau, nu = molchan_curve(y, p, tau_weights)
    return float(1.0 - np.trapezoid(nu, tau))


# --------------------------------------------------------------------------- information gain
def information_gain(y, p, p_ref) -> dict:
    """Log-likelihood gain of forecast p over the reference p_ref (both Bernoulli).

    ig_per_event_bits: [sum log P_model(y) - sum log P_ref(y)] / (number of events), in bits;
                       "bits of information gained per earthquake over climatology".
    ig_per_row_bits:   the same sum divided by the number of rows.
    prob_gain:         G = exp(IG per event in nats); 1 = no gain, 2 = the observed
                       outcomes became on average twice as likely per event.
    """
    y = np.asarray(y, float)
    diff = float(np.sum(_log_lik(y, p) - _log_lik(y, p_ref)))
    n_events = float(y.sum())
    per_event = diff / n_events
    return {"ig_total_nats": diff,
            "ig_per_event_nats": per_event,
            "ig_per_event_bits": per_event / np.log(2),
            "ig_per_row_bits": diff / len(y) / np.log(2),
            "prob_gain": float(np.exp(per_event))}


def extended_metrics(y, p, p_ref) -> dict:
    """All extra metrics of one forecast against the reference forecast p_ref."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    order, starts = _rank_groups(p)
    roc, ap, ass = _ranking_metrics(y, np.ones_like(y), order, starts)
    bs = float(np.mean((p - y) ** 2))
    bs_ref = float(np.mean((np.asarray(p_ref, float) - y) ** 2))
    return {"brier": bs, "bss": 1.0 - bs / bs_ref, "roc_auc": roc, "pr_auc": ap,
            "molchan_ass": ass,
            "molchan_ass_clim_weighted": molchan_area_skill(y, p, tau_weights=p_ref),
            **information_gain(y, p, p_ref),
            "mean_forecast": float(p.mean()), "event_rate": float(y.mean()),
            "n_rows": int(len(y)), "n_events": int(y.sum())}


# --------------------------------------------------------------------------- block bootstrap
BOOT_METRICS = ["bss", "roc_auc", "pr_auc", "ig_per_event_bits", "molchan_ass"]


def week_blocks(weeks, block_weeks: int) -> np.ndarray:
    """Block index for every row: the sorted distinct weeks are cut into consecutive,
    non-overlapping blocks of `block_weeks` weeks (the last block may be shorter)."""
    weeks = pd.to_datetime(pd.Series(np.asarray(weeks)))
    codes, _ = pd.factorize(weeks, sort=True)
    return codes // block_weeks


def bootstrap_weights(blocks, n_boot: int = 1000, seed: int = SEED):
    """Yields one row-weight vector per bootstrap replicate: blocks are drawn with
    replacement (as many draws as there are blocks) and every row gets the number of
    times its block was drawn. Weighted metrics on the original rows are identical to
    metrics on the physically resampled rows."""
    blocks = np.asarray(blocks)
    n_blocks = int(blocks.max()) + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
        yield counts[blocks].astype(float)


def block_bootstrap(y, forecasts: dict, ref: str, weeks, block_weeks: int = 4,
                    n_boot: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Block bootstrap of BSS, ROC-AUC, PR-AUC, information gain and Molchan ASS.

    Why blocks: an M >= 4 earthquake is usually followed by aftershocks in the next
    weeks, so neighbouring weeks are not independent and resampling single rows would
    give confidence intervals that are too narrow. Drawing whole blocks of consecutive
    weeks (with all cells of those weeks) keeps this dependence (and the spatial
    dependence between cells in the same week) inside each resampled block.

    y:         0/1 outcomes
    forecasts: {model name: forecast array}; must contain `ref` (the climatology)
    weeks:     forecast week of every row (defines the blocks)
    Returns one row per (replicate, model) with the metrics in BOOT_METRICS.
    All models are scored on the SAME resampled weeks in a replicate, so paired
    differences can be taken directly (see summarise_bootstrap).
    """
    y = np.asarray(y, float)
    p_ref = np.asarray(forecasts[ref], float)
    se_ref = (p_ref - y) ** 2
    ll_ref = _log_lik(y, p_ref)
    prepared = {}
    for name, p in forecasts.items():
        p = np.asarray(p, float)
        prepared[name] = ((p - y) ** 2, _log_lik(y, p) - ll_ref, _rank_groups(p))
    blocks = week_blocks(weeks, block_weeks)
    rows = []
    for rep, w in enumerate(bootstrap_weights(blocks, n_boot, seed)):
        bs_ref = w @ se_ref
        n_events = w @ y
        for name, (se, dll, (order, starts)) in prepared.items():
            roc, ap, ass = _ranking_metrics(y, w, order, starts)
            rows.append({"rep": rep, "model": name, "bss": 1.0 - (w @ se) / bs_ref,
                         "roc_auc": roc, "pr_auc": ap,
                         "ig_per_event_bits": (w @ dll) / n_events / np.log(2),
                         "molchan_ass": ass})
    return pd.DataFrame(rows)


def model_pairs(models: list, ref: str) -> list:
    """Pairs (a, b) whose difference a - b is reported: every model minus the reference,
    then every pair of non-reference models in the given order (e.g. LR - GB)."""
    others = [m for m in models if m != ref]
    pairs = [(m, ref) for m in others]
    pairs += [(others[i], others[j]) for i in range(len(others)) for j in range(i + 1, len(others))]
    return pairs


def summarise_bootstrap(boot: pd.DataFrame, point: dict, pairs: list,
                        metrics=BOOT_METRICS, level: float = 0.95) -> pd.DataFrame:
    """Percentile confidence intervals.

    boot:  output of block_bootstrap
    point: {model: {metric: value on the full sample}}
    pairs: [(a, b), ...] -> difference a - b; p_le0 = share of replicates with
           a - b <= 0 (a one-sided, p-value-like number: small = a is better than b
           in almost every resample).
    """
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    out = []
    wide = {m: boot.pivot(index="rep", columns="model", values=m) for m in metrics}
    for metric in metrics:
        for model in wide[metric].columns:
            s = wide[metric][model]
            out.append({"kind": "model", "name": model, "metric": metric,
                        "estimate": point[model][metric], "ci_low": s.quantile(lo),
                        "ci_high": s.quantile(hi), "boot_sd": s.std(), "p_le0": np.nan})
        for a, b in pairs:
            d = wide[metric][a] - wide[metric][b]
            out.append({"kind": "difference", "name": f"{a} - {b}", "metric": metric,
                        "estimate": point[a][metric] - point[b][metric],
                        "ci_low": d.quantile(lo), "ci_high": d.quantile(hi),
                        "boot_sd": d.std(), "p_le0": float((d <= 0).mean())})
    return pd.DataFrame(out)
