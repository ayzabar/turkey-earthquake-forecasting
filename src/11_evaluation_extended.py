"""Step 11: Extended evaluation - Molchan diagram, information gain, block bootstrap.

Answers "is the difference between two forecasts statistically meaningful?".
The models are NOT changed: hyperparameters are the frozen ones in
results/selected_params.json and the fitting follows 05/07/09 exactly.

1. Writes the common prediction file data/processed/pred_baselines.parquet:
     valid rows (2016-2019): models fit on train (2005-2015)       (as 05_train_models.py)
     test rows  (2020-):     models fit on train + valid (2005-2019) (as 07_final_test.py)
   Columns: week, cell, period ('valid'/'test'), y, y_main,
            p_climatology, p_logistic_regression, p_gradient_boosting       (raw target y)
            p_climatology__main, p_logistic_regression__main,
            p_gradient_boosting__main                 (mainshock target y_main, as 09_declustered.py:
                                                       models and climatology refit on y_main)
   The script checks that these forecasts reproduce results/test_results.csv,
   results/validation_results.csv and results/declustered_results.csv.
2. Reads EVERY data/processed/pred_*.parquet (e.g. a later pred_etas.parquet), joins
   them on (week, cell, period) and evaluates every p_* column:
     scenario 'raw'       target y,      reference p_climatology,       columns without suffix
     scenario 'mainshock' target y_main, reference p_climatology__main, columns ending in __main
   A model without a __main column is evaluated only in the raw scenario.
3. Metrics (src/metrics_extra.py): Brier, BSS, ROC-AUC, PR-AUC, Molchan area skill score
   (plain and climatology-weighted), information gain per event (bits) and probability gain;
   block bootstrap (1000 replicates, blocks of 1, 4 and 13 weeks; 4 is the main one)
   with 95% intervals for every model and for paired differences.

Inputs:
  data/processed/table.parquet, data/processed/catalog_declustered.parquet,
  results/selected_params.json, results/test_results.csv, results/validation_results.csv,
  results/declustered_results.csv, data/processed/pred_*.parquet (other models, optional)
Outputs:
  data/processed/pred_baselines.parquet
  results/extended_metrics.csv     one row per period x scenario x model
  results/bootstrap_ci.csv         one row per period x scenario x block length x
                                   (model or difference) x metric
  results/figures/12_molchan_test.png, 12_molchan_test_mainshocks.png,
  results/figures/12_bootstrap_bss_test.png

Run from src/:  ../.venv/bin/python 11_evaluation_extended.py
"""
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, SEED, TARGET_MAG
from evaluation import FEATURES, evaluate, fit_climatology, predict_climatology, time_split
from metrics_extra import (block_bootstrap, extended_metrics, model_pairs, molchan_curve,
                           summarise_bootstrap)
from models import gradient_boosting, logistic_regression, predict

_spec = importlib.util.spec_from_file_location("declustered",
                                               Path(__file__).with_name("09_declustered.py"))
declustered_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(declustered_mod)

BUILDERS = {"logistic_regression": ("Logistic regression", logistic_regression),
            "gradient_boosting": ("Gradient boosting", gradient_boosting)}
MAIN_SUFFIX = "__main"
KEYS = ["week", "cell", "period"]
REF = "Climatology"
DISPLAY = {"climatology": "Climatology", "logistic_regression": "Logistic regression",
           "gradient_boosting": "Gradient boosting", "etas": "ETAS"}
SCENARIOS = {"raw": ("y", "Raw target: all M≥4"),
             "mainshock": ("y_main", "Mainshock target: declustered M≥4")}
BLOCK_WEEKS = [1, 4, 13]
MAIN_BLOCK = 4
N_BOOT = 1000
TOL = 1e-9


# --------------------------------------------------------------------------- 1. predictions
def build_baselines() -> pd.DataFrame:
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    cat = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    target_events = cat[cat.mag >= TARGET_MAG - declustered_mod.EPS]
    y_raw = declustered_mod.weekly_target(target_events, table)
    assert np.array_equal(y_raw, table.y.to_numpy()), "target recomputation does not match table"
    mains = target_events[target_events.is_mainshock.astype(bool)]
    table["y_main"] = declustered_mod.weekly_target(mains, table)

    train, valid, test = time_split(table)
    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)

    parts = []
    for period, fit_rows, ev_rows in [("valid", train, valid),
                                      ("test", pd.concat([train, valid]), test)]:
        out = ev_rows[["week", "cell"]].assign(period=period, y=ev_rows.y, y_main=ev_rows.y_main)
        for target, suffix in [("y", ""), ("y_main", MAIN_SUFFIX)]:
            fit = fit_rows.assign(y=fit_rows[target])
            out["p_climatology" + suffix] = predict_climatology(fit_climatology(fit), ev_rows)
            for key, (name, builder) in BUILDERS.items():
                model = builder(**params[name]).fit(fit[FEATURES], fit.y)
                out[f"p_{key}{suffix}"] = predict(model, ev_rows)
        parts.append(out)
    pred = pd.concat(parts, ignore_index=True)
    pred.to_parquet(PROCESSED_DIR / "pred_baselines.parquet", index=False)
    print(f"Wrote pred_baselines.parquet: {len(pred):,} rows "
          f"({(pred.period == 'valid').sum():,} valid, {(pred.period == 'test').sum():,} test)")
    return pred


def check_reproduction(pred: pd.DataFrame):
    """The forecasts must give exactly the numbers already reported by 05, 07 and 09."""
    names = {"Climatology": "p_climatology", "Logistic regression": "p_logistic_regression",
             "Gradient boosting": "p_gradient_boosting"}
    cols = ["brier", "bss", "roc_auc", "pr_auc", "mean_forecast", "event_rate"]

    def scores(period, target, suffix):
        d = pred[pred.period == period]
        ref = d["p_climatology" + suffix]
        return pd.DataFrame({m: evaluate(d[target], d[c + suffix], ref)
                             for m, c in names.items()}).T

    test = scores("test", "y", "")
    diff = (test[cols] - pd.read_csv(RESULTS_DIR / "test_results.csv", index_col="model")
            .loc[test.index, cols]).abs().to_numpy().max()
    print(f"Test (raw) vs results/test_results.csv: max abs difference {diff:.1e}")
    if diff > TOL:
        raise RuntimeError("test forecasts do not reproduce results/test_results.csv")

    valid = scores("valid", "y", "")
    diff = (valid[cols] - pd.read_csv(RESULTS_DIR / "validation_results.csv", index_col="model")
            .loc[valid.index, cols]).abs().to_numpy().max()
    print(f"Validation (raw) vs results/validation_results.csv: max abs difference {diff:.1e}")

    dec = pd.read_csv(RESULTS_DIR / "declustered_results.csv")
    for period, label in [("valid", "validation"), ("test", "test")]:
        s = scores(period, "y_main", MAIN_SUFFIX)
        ref = dec[(dec.period == label) & (dec.scenario == "declustered")].set_index("model")
        diff = (s[["bss", "roc_auc", "pr_auc", "event_rate"]]
                - ref.loc[s.index, ["bss", "roc_auc", "pr_auc", "event_rate"]]).abs().to_numpy().max()
        print(f"{label} (mainshock) vs results/declustered_results.csv: "
              f"max abs difference {diff:.1e}")
        if diff > TOL:
            warnings.warn(f"{label} mainshock forecasts differ from declustered_results.csv")


# --------------------------------------------------------------------------- 2. join all models
def load_all_predictions(base: pd.DataFrame) -> dict:
    """{period: DataFrame} with the baseline columns plus every p_* column of every other
    data/processed/pred_*.parquet. Joined per period on (week, cell, period) by an inner
    join; a file without rows for a period is skipped for that period."""
    base = base.copy()
    base["week"] = pd.to_datetime(base.week)
    others = sorted(p for p in PROCESSED_DIR.glob("pred_*.parquet")
                    if p.name != "pred_baselines.parquet")
    out = {}
    for period in ["valid", "test"]:
        df = base[base.period == period]
        for path in others:
            extra = pd.read_parquet(path)
            missing = [k for k in KEYS if k not in extra.columns]
            if missing:
                warnings.warn(f"{path.name}: missing key columns {missing}, skipped")
                continue
            extra["week"] = pd.to_datetime(extra.week)
            extra = extra[extra.period == period]
            p_cols = [c for c in extra.columns if c.startswith("p_")]
            clash = [c for c in p_cols if c in df.columns]
            if clash:
                warnings.warn(f"{path.name}: columns {clash} already exist, ignored")
                p_cols = [c for c in p_cols if c not in clash]
            if extra.empty or not p_cols:
                print(f"  {path.name}: no rows / no new p_* columns for {period}, skipped")
                continue
            merged = df.merge(extra[KEYS + p_cols + [c for c in ["y", "y_main"] if c in extra]],
                              on=KEYS, how="inner", suffixes=("", "__other"))
            if len(merged) != len(df) or len(merged) != len(extra):
                warnings.warn(f"{period}: {path.name} has {len(extra):,} rows, baselines "
                              f"{len(df):,}; inner join keeps {len(merged):,}. All models are "
                              f"evaluated on the common rows only.")
            for c in ["y", "y_main"]:
                if c + "__other" in merged:
                    if not (merged[c] == merged[c + "__other"]).all():
                        warnings.warn(f"{path.name}: column {c} differs from the baselines; "
                                      f"the baseline target is used")
                    merged = merged.drop(columns=c + "__other")
            print(f"  {period}: added {p_cols} from {path.name}")
            df = merged
        out[period] = df.reset_index(drop=True)
    return out


def display_name(key: str) -> str:
    return DISPLAY.get(key, key.upper() if len(key) <= 4 else key.replace("_", " ").capitalize())


def scenario_forecasts(df: pd.DataFrame, scenario: str) -> dict:
    """{display name: forecast array} for one scenario; the reference comes first."""
    cols = [c for c in df.columns if c.startswith("p_")]
    if scenario == "raw":
        cols = [c for c in cols if not c.endswith(MAIN_SUFFIX)]
        keys = {c: c[2:] for c in cols}
    else:
        raw_keys = [c[2:] for c in cols if not c.endswith(MAIN_SUFFIX)]
        cols = [c for c in cols if c.endswith(MAIN_SUFFIX)]
        keys = {c: c[2:-len(MAIN_SUFFIX)] for c in cols}
        skipped = [k for k in raw_keys if k not in keys.values()]
        if skipped:
            print(f"  mainshock scenario: no {MAIN_SUFFIX} column for {skipped}, not evaluated")
    fc = {display_name(k): df[c].to_numpy(float) for c, k in keys.items()}
    return {REF: fc.pop(REF), **fc}


# --------------------------------------------------------------------------- 3. evaluation
def evaluate_all(data: dict):
    metric_rows, ci_parts, curves = [], [], {}
    for period, df in data.items():
        for scenario, (target, _) in SCENARIOS.items():
            y = df[target].to_numpy(float)
            fc = scenario_forecasts(df, scenario)
            point = {m: extended_metrics(y, p, fc[REF]) for m, p in fc.items()}
            for m, r in point.items():
                metric_rows.append({"period": period, "scenario": scenario, "model": m, **r})
            pairs = model_pairs(list(fc), REF)
            for L in BLOCK_WEEKS:
                boot = block_bootstrap(y, fc, REF, df.week, L, N_BOOT, SEED)
                s = summarise_bootstrap(boot, point, pairs)
                ci_parts.append(s.assign(period=period, scenario=scenario, block_weeks=L))
                print(f"  bootstrap done: {period:5s} {scenario:9s} block {L:2d} weeks", flush=True)
            curves[(period, scenario)] = (y, fc)
    metrics = pd.DataFrame(metric_rows)
    ci = pd.concat(ci_parts, ignore_index=True)
    ci = ci[["period", "scenario", "block_weeks", "kind", "name", "metric", "estimate",
             "ci_low", "ci_high", "boot_sd", "p_le0"]]
    return metrics, ci, curves


# --------------------------------------------------------------------------- 4. figures
COLORS = {"Climatology": "#555555", "Logistic regression": "#4C72B0",
          "Gradient boosting": "#DD8452"}
EXTRA_COLORS = ["#55A868", "#C44E52", "#8172B2", "#937860"]


def color(model: str, models: list) -> str:
    if model in COLORS:
        return COLORS[model]
    others = [m for m in models if m not in COLORS]
    return EXTRA_COLORS[others.index(model) % len(EXTRA_COLORS)]


def plot_molchan(y, fc: dict, path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, weighted in zip(axes, [False, True]):
        for m, p in fc.items():
            w = fc[REF] if weighted else None
            tau, nu = molchan_curve(y, p, w)
            ass = 1 - np.trapezoid(nu, tau)
            ax.plot(tau, nu, color=color(m, list(fc)), lw=1.8, label=f"{m} (ASS = {ass:.3f})")
        ax.plot([0, 1], [1, 0], "k--", lw=1, label="Random (diagonal)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")
        if weighted:
            ax.set_xlabel("τ: share of climatology-expected events under alarm")
            ax.set_title("(b) Space weighted by climatology")
        else:
            ax.set_xlabel("τ: fraction of cell-weeks under alarm")
            ax.set_title("(a) Plain Molchan diagram")
        ax.set_ylabel("ν: fraction of events missed")
    fig.suptitle(title + f"  (n = {len(y):,} cell-weeks, {int(y.sum()):,} positive)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


REF_PAIR_MODEL = "Logistic regression"


def plot_bootstrap(ci: pd.DataFrame, path, years: str):
    sub = ci[(ci.period == "test") & (ci.block_weeks == MAIN_BLOCK) & (ci.metric == "bss")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5),
                             gridspec_kw={"width_ratios": [1, 1.25]})
    for row, (scenario, (_, label)) in enumerate(SCENARIOS.items()):
        s = sub[sub.scenario == scenario]
        for col, kind in enumerate(["model", "difference"]):
            ax = axes[row, col]
            d = s[s.kind == kind]
            if kind == "difference":
                # Only pairs with logistic regression (the main model) are drawn, so that the
                # panel stays readable; all pairs are in results/bootstrap_ci.csv.
                d = d[d.name.str.contains(REF_PAIR_MODEL) & ~d.name.str.contains("Climatology")]
            d = d.iloc[::-1]
            ypos = np.arange(len(d))
            err = np.vstack([d.estimate - d.ci_low, d.ci_high - d.estimate])
            names = list(d.name)
            cols = [color(n, names) if kind == "model" else "#333333" for n in names]
            for i in range(len(d)):
                ax.errorbar(d.estimate.iloc[i], ypos[i], xerr=err[:, [i]], fmt="o",
                            color=cols[i], capsize=4, ms=6, lw=1.8)
                if kind == "difference":
                    ax.annotate(f"P(diff ≤ 0) = {d.p_le0.iloc[i]:.3f}",
                                (d.ci_high.iloc[i], ypos[i]), xytext=(6, 0),
                                textcoords="offset points", va="center", fontsize=8.5)
            ax.axvline(0, color="k", lw=0.9)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.set_yticks(ypos, names, fontsize=9)
            ax.set_ylim(-0.6, len(d) - 0.4)
            ax.grid(axis="x", alpha=0.3)
            if kind == "difference":
                lo, hi = d.ci_low.min(), d.ci_high.max()
                ax.set_xlim(min(lo, 0) - 0.1 * (hi - lo), hi + 0.55 * (hi - lo))
                ax.set_title(f"{label}\npaired BSS differences with logistic regression (95% CI)",
                             fontsize=10)
            else:
                ax.set_title(f"{label}\nBSS vs climatology (95% CI)", fontsize=10)
            if row == 1:
                ax.set_xlabel("Brier skill score" if kind == "model" else "Difference in BSS")
    fig.suptitle(f"Test period{years}: block bootstrap ({N_BOOT} replicates, "
                 f"{MAIN_BLOCK}-week blocks)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    pred = build_baselines()
    check_reproduction(pred)
    data = load_all_predictions(pred)
    metrics, ci, curves = evaluate_all(data)
    metrics.to_csv(RESULTS_DIR / "extended_metrics.csv", index=False)
    ci.to_csv(RESULTS_DIR / "bootstrap_ci.csv", index=False)

    show = ["bss", "roc_auc", "pr_auc", "molchan_ass", "molchan_ass_clim_weighted",
            "ig_per_event_bits", "prob_gain", "n_events"]
    print("\nExtended metrics:\n" + metrics.set_index(["period", "scenario", "model"])[show]
          .round(4).to_string())
    main_ci = ci[(ci.block_weeks == MAIN_BLOCK) & (ci.metric.isin(["bss", "ig_per_event_bits"]))]
    print(f"\nBootstrap ({MAIN_BLOCK}-week blocks):\n" + main_ci.drop(columns="block_weeks")
          .round(4).to_string(index=False))

    test_weeks = data["test"].week
    years = f" ({test_weeks.dt.year.min()}–{test_weeks.dt.year.max()})"
    y, fc = curves[("test", "raw")]
    plot_molchan(y, fc, FIGURES_DIR / "12_molchan_test.png",
                 f"Molchan diagram, test{years}, all M≥4")
    y, fc = curves[("test", "mainshock")]
    plot_molchan(y, fc, FIGURES_DIR / "12_molchan_test_mainshocks.png",
                 f"Molchan diagram, test{years}, M≥4 mainshocks")
    plot_bootstrap(ci, FIGURES_DIR / "12_bootstrap_bss_test.png", years)


if __name__ == "__main__":
    main()
