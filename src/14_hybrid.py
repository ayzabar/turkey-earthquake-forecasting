"""Step 14: ETAS recalibration and ETAS + ML hybrid models (stacking on the validation period).

Why: the raw ETAS probabilities are systematically too low (mean forecast / event rate
0.82 on validation, 0.72 on test): within-week secondary aftershocks are not simulated,
and the catalog's magnitude type changes around 2011, so the M >= Mc -> M >= 4 scaling
with the training b-value is too small afterwards. Here we ask (1) how much a simple
recalibration fixes, and (2) whether combining ETAS with the ML features beats both.

Design (stacking). ETAS has no out-of-sample forecasts for the training weeks, so every
second-level model is fitted on the VALIDATION period (2016-2019) and evaluated ONCE on
the TEST period (2020-). Inputs on validation are out-of-sample (ETAS and LR fitted on
2005-2015); inputs on test come from the 2005-2019 fits (same rule as 07 and 10). The
fitted second-level model is applied to test unchanged. The test period is never used
for fitting or selection.

Second-level models (all logistic regressions, fitted on validation):
  ETAS calibrated  logit(p) = a + b * logit(p_etas)                       (Platt, no penalty)
  LR calibrated    logit(p) = a + b * logit(p_logistic_regression)        (same, for fairness)
  Hybrid blend     logit(p) = a + w1 * logit(p_etas) + w2 * logit(p_lr)   (no penalty)
  Hybrid LR        models.logistic_regression(C) on FEATURES + logit(p_etas) (log transform
                   + standardisation as in models.py). C chosen inside validation:
                   fit 2016-2017, score 2018-2019 by BSS (rule of 05: grid from simple to
                   complex, a setting must beat the best by MIN_GAIN), then refit on all
                   of 2016-2019.
Extra rows (CSV only): ETAS isotonic recalibration, and "LR features, valid-only fit"
(the hybrid LR without the ETAS input) to separate the effect of the ETAS input from the
effect of fitting on 2016-2019 only.
Each model is fitted for the raw target y and for the mainshock target y_main (inputs
p_logistic_regression__main and climatology p_climatology__main for the latter).

Inputs:
  data/processed/table.parquet, data/processed/pred_etas.parquet,
  data/processed/pred_baselines.parquet, results/selected_params.json (LR C grid origin)
Outputs:
  data/processed/pred_hybrid.parquet   week, cell, period ('test' only), p_etas_calibrated,
                                       p_hybrid_lr, p_hybrid_blend, p_lr_calibrated
                                       (+ the same with suffix __main for y_main)
  results/hybrid_results.csv           period ('valid_inner' = fit 2016-17 / score 2018-19,
                                       'test'), target, model, metrics, fitted parameters
  results/figures/15_reliability_hybrid_test.png, 15_hybrid_comparison.png,
  results/figures/15_hybrid_lr_coefficients.png

Run from src/:  ../.venv/bin/python 14_hybrid.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from config import FIGURES_DIR, HORIZON_DAYS, PROCESSED_DIR, RESULTS_DIR, TEST_START
from evaluation import FEATURES, evaluate, plot_reliability, time_split
from models import logistic_regression

KEYS = ["week", "cell", "period"]
EPS = 1e-6
INNER_SPLIT = "2018-01-01"                       # validation-internal time split
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]   # same grid as 05_train_models
MIN_GAIN = 1e-4
HYBRID_FEATURES = FEATURES + ["logit_etas"]
# target name -> (target column, LR input column, climatology column, output suffix)
TARGETS = {"raw": ("y", "p_logistic_regression", "p_climatology", ""),
           "mainshock": ("y_main", "p_logistic_regression__main", "p_climatology__main",
                         "__main")}


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def unpenalised_lr():
    return LogisticRegression(alpha=0.0, max_iter=5000)


def load() -> dict:
    """{'valid': rows, 'test': rows} with features, targets, ETAS and baseline forecasts."""
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    _, valid, test = time_split(table)
    etas = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet")
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    out = {}
    for period, rows in [("valid", valid), ("test", test)]:
        df = rows[["week", "cell"] + FEATURES + ["y"]].assign(period=period)
        e = etas[etas.period == period][KEYS + ["p_etas", "y", "y_main"]]
        b = base[base.period == period].drop(columns=["y_main"])
        df = (df.merge(e, on=KEYS, suffixes=("", "_etas"))
                .merge(b, on=KEYS, suffixes=("", "_base")))
        assert len(df) == len(rows) == len(e) == len(b), f"{period}: key mismatch"
        assert (df.y == df.y_etas).all() and (df.y == df.y_base).all(), "targets differ"
        df["logit_etas"] = logit(df.p_etas)
        out[period] = df.drop(columns=["y_etas", "y_base"]).sort_values(KEYS[:2]) \
                        .reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- model fitting
def fit_platt(x_logit, y) -> tuple:
    m = unpenalised_lr().fit(np.c_[x_logit], y)
    return m, {"a": float(m.intercept_[0]), "b": float(m.coef_[0, 0])}


def fit_blend(df, lr_col, y) -> tuple:
    X = np.c_[df.logit_etas, logit(df[lr_col])]
    m = unpenalised_lr().fit(X, y)
    return m, {"a": float(m.intercept_[0]), "w_etas": float(m.coef_[0, 0]),
               "w_lr": float(m.coef_[0, 1])}


def select_c(fit_rows, eval_rows, cols, target, clim_col) -> tuple:
    """Rule of 05_train_models: smallest C (strongest penalty) first, a larger C must
    improve the inner BSS by more than MIN_GAIN."""
    best_c, best_bss, scores = None, -np.inf, {}
    for c in C_GRID:
        m = logistic_regression(c).fit(fit_rows[cols], fit_rows[target])
        bss = evaluate(eval_rows[target], m.predict_proba(eval_rows[cols])[:, 1],
                       eval_rows[clim_col])["bss"]
        scores[c] = bss
        if bss > best_bss + MIN_GAIN:
            best_c, best_bss = c, bss
    return best_c, scores


def fit_all(fit_rows, apply_rows, scenario, inner_eval=None) -> tuple:
    """Fits every second-level model on fit_rows and predicts apply_rows.
    Returns ({model name: forecast}, {model name: params}, hybrid LR pipeline)."""
    target, lr_col, clim_col, _ = TARGETS[scenario]
    y = fit_rows[target].to_numpy()
    preds, params = {}, {}

    m, params["ETAS calibrated"] = fit_platt(fit_rows.logit_etas, y)
    preds["ETAS calibrated"] = m.predict_proba(np.c_[apply_rows.logit_etas])[:, 1]

    iso = IsotonicRegression(y_min=EPS, y_max=1.0, out_of_bounds="clip").fit(fit_rows.p_etas, y)
    preds["ETAS isotonic"] = iso.predict(apply_rows.p_etas)
    params["ETAS isotonic"] = {"n_steps": int(len(iso.X_thresholds_))}

    m, params["LR calibrated"] = fit_platt(logit(fit_rows[lr_col]), y)
    preds["LR calibrated"] = m.predict_proba(np.c_[logit(apply_rows[lr_col])])[:, 1]

    m, params["Hybrid blend"] = fit_blend(fit_rows, lr_col, y)
    preds["Hybrid blend"] = m.predict_proba(
        np.c_[apply_rows.logit_etas, logit(apply_rows[lr_col])])[:, 1]

    hybrid = None
    for name, cols in [("Hybrid LR", HYBRID_FEATURES), ("LR features, valid-only fit", FEATURES)]:
        if inner_eval is None:                    # inner evaluation itself: use C = 0.1
            c, scores = 0.1, {}
        else:
            c, scores = select_c(*inner_eval, cols, target, clim_col)
        m = logistic_regression(c).fit(fit_rows[cols], y)
        preds[name] = m.predict_proba(apply_rows[cols])[:, 1]
        params[name] = {"C": c, **{f"inner_bss_C={k:g}": round(v, 5) for k, v in scores.items()}}
        if name == "Hybrid LR":
            hybrid = m
            coefs = m[-1].coef_[0]
            params[name]["std_coef_logit_etas"] = float(coefs[-1])
    return preds, params, hybrid


def score(rows, preds, scenario, period, params=None) -> list:
    target, lr_col, clim_col, _ = TARGETS[scenario]
    y, p_clim = rows[target], rows[clim_col]
    ref = {"Climatology": p_clim, "Logistic regression": rows[lr_col], "ETAS (raw)": rows.p_etas}
    if scenario == "raw":
        ref["Gradient boosting"] = rows.p_gradient_boosting
    else:
        ref["Gradient boosting"] = rows.p_gradient_boosting__main
    out = []
    for name, p in {**ref, **preds}.items():
        out.append({"period": period, "target": scenario, "model": name,
                    **evaluate(y, p, p_clim), "n_rows": len(y),
                    "params": json.dumps(params.get(name, {})) if params else "{}"})
    return out


# --------------------------------------------------------------------------- figures
def plot_comparison(res: pd.DataFrame, path):
    order = ["Climatology", "Logistic regression", "Gradient boosting", "ETAS (raw)",
             "ETAS calibrated", "LR calibrated", "LR features, valid-only fit",
             "Hybrid blend", "Hybrid LR"]
    r = res.set_index("model").loc[order]
    colors = ["#9e9e9e", "#1f77b4", "#1f77b4", "#d62728", "#d62728", "#1f77b4", "#1f77b4",
              "#2ca02c", "#2ca02c"]
    alphas = [1, 1, 0.6, 0.6, 1, 0.6, 0.35, 0.7, 1]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    for ax, (col, label) in zip(axes, [("bss", "Brier skill score vs climatology"),
                                       ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]):
        y = np.arange(len(order))[::-1]
        for yi, v, c, a in zip(y, r[col], colors, alphas):
            ax.barh(yi, v, color=c, alpha=a)
            ax.text(v, yi, f" {v:.3f}", va="center", fontsize=8)
        ax.set_yticks(y, [o.replace("LR features, valid-only fit",
                                    "LR, valid-only fit (no ETAS)") for o in order])
        ax.set_title(label)
        lo = 0.7 if col == "roc_auc" else 0
        ax.set_xlim(lo, r[col].max() * 1.15 if col != "roc_auc" else 0.9)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Test period (2020-): ML, ETAS and hybrid forecasts "
                 "(second-level models fitted on 2016-2019)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coefficients(model, path):
    coefs = pd.Series(model[-1].coef_[0], index=HYBRID_FEATURES).rename(
        {"logit_etas": "ETAS logit(p)"})
    coefs = coefs.reindex(coefs.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    colors = ["#d62728" if k == "ETAS logit(p)" else "#1f77b4" for k in coefs.index]
    ax.barh(coefs.index, coefs.values, color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Standardised coefficient (log-odds per 1 SD)")
    ax.set_title("Hybrid LR: weight of the ETAS input vs ML features\n"
                 "(fitted on 2016-2019, raw target)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    data = load()
    valid, test = data["valid"], data["test"]
    assert valid.week.max() + pd.Timedelta(days=HORIZON_DAYS) <= pd.Timestamp(TEST_START)
    assert test.week.min() >= pd.Timestamp(TEST_START)
    inner_end = valid.week + pd.Timedelta(days=HORIZON_DAYS)
    inner_fit = valid[inner_end <= INNER_SPLIT]
    inner_eval = valid[valid.week >= INNER_SPLIT]
    print(f"Validation {len(valid):,} rows (inner fit {len(inner_fit):,}, inner eval "
          f"{len(inner_eval):,}), test {len(test):,} rows")

    rows, out = [], test[KEYS].copy()
    hybrid_model = None
    for scenario, (_, _, _, suffix) in TARGETS.items():
        # Inner check (inside validation only): fit 2016-17, score 2018-19
        p_in, par_in, _ = fit_all(inner_fit, inner_eval, scenario)
        rows += score(inner_eval, p_in, scenario, "valid_inner", par_in)
        # Final: fit on all validation weeks, apply once to test
        p_te, par_te, model = fit_all(valid, test, scenario, (inner_fit, inner_eval))
        rows += score(test, p_te, scenario, "test", par_te)
        for name, col in [("ETAS calibrated", "p_etas_calibrated"), ("Hybrid LR", "p_hybrid_lr"),
                          ("Hybrid blend", "p_hybrid_blend"), ("LR calibrated", "p_lr_calibrated")]:
            out[col + suffix] = p_te[name]
        if scenario == "raw":
            hybrid_model, p_test_raw = model, p_te
        print(f"\n[{scenario}] fitted parameters (on 2016-2019):")
        for k, v in par_te.items():
            print(f"  {k:28s} {v}")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "hybrid_results.csv", index=False)
    out.to_parquet(PROCESSED_DIR / "pred_hybrid.parquet", index=False)
    cols = ["brier", "bss", "roc_auc", "pr_auc", "mean_forecast", "event_rate"]
    for (period, scenario), g in res.groupby(["period", "target"], sort=False):
        print(f"\n{period} / {scenario}\n" + g.set_index("model")[cols].round(4).to_string())

    # Figures (raw target, test)
    plot_reliability({"ETAS (raw)": test.p_etas, "ETAS calibrated": p_test_raw["ETAS calibrated"],
                      "Logistic regression": test.p_logistic_regression,
                      "Hybrid LR": p_test_raw["Hybrid LR"]},
                     test.y, FIGURES_DIR / "15_reliability_hybrid_test.png",
                     "Reliability on test (2020-): ETAS recalibration and hybrid")
    plot_comparison(res[(res.period == "test") & (res.target == "raw")],
                    FIGURES_DIR / "15_hybrid_comparison.png")
    plot_coefficients(hybrid_model, FIGURES_DIR / "15_hybrid_lr_coefficients.png")
    coefs = pd.Series(hybrid_model[-1].coef_[0], index=HYBRID_FEATURES)
    print("\nHybrid LR standardised coefficients (raw target):\n"
          + coefs.reindex(coefs.abs().sort_values(ascending=False).index).round(3).to_string())


if __name__ == "__main__":
    main()
