"""Step 26: Probabilities of larger earthquakes (M >= 5, M >= 6) by Gutenberg-Richter scaling.

In two sentences: large earthquakes are too rare to train a model on, so we convert every
existing weekly M >= 4 forecast to M >= 5 and M >= 6 with the Gutenberg-Richter law,
P_M = 1 - (1 - P4)^(10^(-b (M - 4))), using one b-value estimated on the training period
(2005-2015) only. We then check on the validation period (2016-2019) and on the test period
(2020-) whether the converted forecasts predict the right number of large-event cell-weeks
and whether they beat the converted climatology.

Nothing is refit or tuned on the test period: the M >= 4 forecasts are read from
pred_baselines.parquet / pred_etas.parquet (validation rows fit on 2005-2015, test rows on
2005-2019) and b comes from 2005-2015 events (M >= Mc = 3.2, whole region).

Steps
1. b-value (Aki-Utsu maximum likelihood) on 2005-2015 with a Shi-Bolt standard error, an
   event bootstrap and a year-block bootstrap (resampling whole years keeps aftershock
   sequences together). b for validation, test and for M >= 4 only: description.
2. Targets y5, y6 for every (cell, week) row (same window and cells as table.y).
3. Converted forecasts for climatology, logistic regression, gradient boosting and ETAS,
   plus a direct climatology for each target magnitude (each cell's share of training
   weeks with an M >= 5 (M >= 6) event, shrunk towards the regional mean exactly as
   evaluation.fit_climatology; fit rows as for the M >= 4 climatology: 2005-2015 for the
   validation rows, 2005-2019 for the test rows).
4. Evaluation per period and magnitude: observed vs expected number of positive
   cell-weeks with the N-test (csep.n_test), Brier skill score vs the converted
   climatology, information gain per event vs the converted climatology, ROC-AUC;
   4-week block-bootstrap 95% intervals for BSS and information gain. The training period
   (in-sample climatology) is added as a check of the conversion itself.
5. Rank (among the 136 cells of the week) of every M >= 6 cell-week under each model.
6. Sensitivity: b - 0.1 and b + 0.1 (counts, BSS, information gain; no bootstrap).

Inputs:
  data/processed/catalog_clean.parquet, table.parquet, pred_baselines.parquet,
  pred_etas.parquet, catalog_declustered.parquet (optional, mainshock flag only)
Outputs:
  results/large_magnitude_b_value.csv, results/large_magnitude_results.csv,
  results/large_magnitude_m6_ranks.csv
  results/figures/27_large_magnitude_counts.png       expected vs observed per test year
  results/figures/27_large_magnitude_reliability.png  reliability of P(M >= 5), test
  results/figures/27_direct_vs_scaled_climatology.png per-cell M >= 5 climatology
  data/processed/large_magnitude_predictions.parquet  (not pred_*: that prefix is merged by
                                                       11_evaluation_extended as M >= 4)

Run from src/:  ../.venv/bin/python 26_large_magnitude.py
"""
import importlib.util
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

from config import (FEATURE_MC, FIGURES_DIR, HORIZON_DAYS, PROCESSED_DIR, RESULTS_DIR, SEED,
                    TARGET_MAG, TEST_START, TRAIN_START, VALID_START)
from csep import n_test
from evaluation import brier, fit_climatology, predict_climatology, time_split
from magnitude_scaling import (EPS, b_value_se_shi_bolt, build_table_mod, scale_probability,
                               weekly_targets)
from metrics_extra import block_bootstrap, information_gain

_spec = importlib.util.spec_from_file_location("clean_eda_lm",
                                               Path(__file__).with_name("02_clean_eda.py"))
clean_eda = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean_eda)

MODELS = {"Climatology": "climatology", "Logistic regression": "logistic_regression",
          "Gradient boosting": "gradient_boosting", "ETAS": "etas"}
DIRECT = "climatology_direct"        # direct climatology of the target magnitude
REF = "climatology"                  # reference: the converted M >= 4 climatology
M_TARGETS = [5.0, 6.0]
BOOT_CASES = ["b", "b_m4"]          # b cases that get bootstrap intervals
N_BOOT = 1000
BLOCK_WEEKS = 4
N_BOOT_B = 1000
COLORS = {"climatology": "#7f7f7f", "logistic_regression": "#1f5fa8",
          "gradient_boosting": "#2ca02c", "etas": "#d62728", DIRECT: "#9467bd"}
LABELS = {**{v: k for k, v in MODELS.items()}, DIRECT: "Direct climatology"}
PERIODS = {"train": (TRAIN_START, VALID_START), "valid": (VALID_START, TEST_START),
           "test": (TEST_START, None)}


def mtag(m: float) -> str:
    return f"{int(m)}" if float(m).is_integer() else str(m).replace(".", "")


# --------------------------------------------------------------------------- 1. b-value
def b_value_table(catalog: pd.DataFrame, end_of_data) -> pd.DataFrame:
    """b-value per period (M >= FEATURE_MC, whole region) with intervals."""
    rng = np.random.default_rng(SEED)
    rows = []
    specs = [("train", TRAIN_START, VALID_START, FEATURE_MC, True),
             ("train", TRAIN_START, VALID_START, TARGET_MAG, False),
             ("valid", VALID_START, TEST_START, FEATURE_MC, False),
             # ML-dominated era before the test period (EMSC magnitude types change in
             # 2011, see 16_catalog_homogeneity): description only
             ("ml_era_2011_2019", "2011-01-01", TEST_START, FEATURE_MC, False),
             ("test", TEST_START, end_of_data, FEATURE_MC, False)]
    for period, start, end, mc, used in specs:
        ev = catalog[(catalog.time >= start) & (catalog.time < end) & (catalog.mag >= mc - EPS)]
        mag = ev.mag.to_numpy()
        b = clean_eda.b_value(ev.mag, mc)
        se = b_value_se_shi_bolt(mag, mc)
        # Event bootstrap
        boot_ev = [clean_eda.b_value(pd.Series(rng.choice(mag, len(mag))), mc)
                   for _ in range(N_BOOT_B)]
        # Year-block bootstrap: resample whole calendar years (keeps sequences together)
        years = ev.time.dt.year.to_numpy()
        uniq = np.unique(years)
        by_year = {y: mag[years == y] for y in uniq}
        boot_yr = []
        for _ in range(N_BOOT_B):
            pick = rng.choice(uniq, len(uniq))
            boot_yr.append(clean_eda.b_value(pd.Series(np.concatenate([by_year[y] for y in pick])),
                                             mc))
        rows.append({"period": period, "start": str(pd.Timestamp(start).date()),
                     "end": str(pd.Timestamp(end).date()), "mc": mc, "n_events": len(mag),
                     "b": b, "se_shi_bolt": se,
                     "ci_low_event_boot": np.quantile(boot_ev, 0.025),
                     "ci_high_event_boot": np.quantile(boot_ev, 0.975),
                     "ci_low_year_boot": np.quantile(boot_yr, 0.025),
                     "ci_high_year_boot": np.quantile(boot_yr, 0.975),
                     "used_for_scaling": used})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 2-3. forecasts
def load_predictions() -> pd.DataFrame:
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    etas = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet")
    pred = base[["week", "cell", "period", "y", "p_climatology", "p_logistic_regression",
                 "p_gradient_boosting"]].merge(
        etas[["week", "cell", "period", "p_etas", "y"]], on=["week", "cell", "period"],
        suffixes=("", "_etas"), validate="one_to_one")
    assert len(pred) == len(base) == len(etas)
    assert (pred.y == pred.y_etas).all()
    return pred.drop(columns="y_etas").sort_values(["period", "week", "cell"]).reset_index(drop=True)


def direct_climatology(table: pd.DataFrame, pred: pd.DataFrame, y_col: str) -> np.ndarray:
    """Per-cell climatology of the target y_col, fit like the M >= 4 climatology:
    validation rows from 2005-2015, test rows from 2005-2019."""
    train, valid, _ = time_split(table)
    out = np.full(len(pred), np.nan)
    for period, fit_rows in [("valid", train), ("test", pd.concat([train, valid]))]:
        clim = fit_climatology(fit_rows.assign(y=fit_rows[y_col]))
        mask = (pred.period == period).to_numpy()
        out[mask] = predict_climatology(clim, pred[mask])
    return out


def converted(pred: pd.DataFrame, b: float, m: float) -> dict:
    return {key: scale_probability(pred[f"p_{key}"].to_numpy(), b, m) for key in MODELS.values()}


# --------------------------------------------------------------------------- 4. evaluation
def bootstrap_ci(y, forecasts: dict, weeks) -> dict:
    """{model: (bss_lo, bss_hi, ig_lo, ig_hi)} from a 4-week block bootstrap.
    Replicates without any event have no information gain and are dropped."""
    with np.errstate(divide="ignore", invalid="ignore"):   # replicates without events
        boot = block_bootstrap(y, forecasts, REF, weeks, BLOCK_WEEKS, N_BOOT, SEED)
    out = {}
    for model, g in boot.groupby("model"):
        ig = g.ig_per_event_bits.replace([np.inf, -np.inf], np.nan).dropna()
        out[model] = (g.bss.quantile(0.025), g.bss.quantile(0.975),
                      ig.quantile(0.025) if len(ig) else np.nan,
                      ig.quantile(0.975) if len(ig) else np.nan)
    return out


def evaluate_set(y, forecasts: dict, weeks, with_ci: bool) -> list:
    y = np.asarray(y)
    p_ref = forecasts[REF]
    bs_ref = brier(y, p_ref)
    ci = bootstrap_ci(y, forecasts, weeks) if with_ci and y.sum() > 0 else {}
    rows = []
    for key, p in forecasts.items():
        nt = n_test(y, p)
        row = {"model": key, "n_rows": len(y), "n_weeks": int(pd.Series(weeks).nunique()),
               **{k: nt[k] for k in ["n_obs", "n_exp", "n_low", "n_high", "delta1", "delta2",
                                     "n_verdict"]},
               "obs_exp_ratio": nt["n_obs"] / nt["n_exp"],
               "brier": brier(y, p), "bss": 1 - brier(y, p) / bs_ref,
               "mean_forecast": float(np.mean(p))}
        if y.sum() > 0:
            ig = information_gain(y, p, p_ref)
            row.update(ig_per_event_bits=ig["ig_per_event_bits"], prob_gain=ig["prob_gain"],
                       roc_auc=roc_auc_score(y, p))
        if key in ci:
            row.update(bss_ci_low=ci[key][0], bss_ci_high=ci[key][1],
                       ig_ci_low=ci[key][2], ig_ci_high=ci[key][3])
        rows.append(row)
    return rows


def events_in_active_cells(catalog, active, m, start, end) -> int:
    """Number of events (not cell-weeks) with mag >= m in the active cells."""
    ev = catalog[(catalog.mag >= m - EPS) & (catalog.time >= start) & (catalog.time < end)]
    ev = build_table_mod.assign_cells(ev)
    _, n_lon = build_table_mod.grid_shape()
    return int((ev.i_lat * n_lon + ev.i_lon).isin(active).sum())


# --------------------------------------------------------------------------- 5. ranks
def m6_ranks(pred: pd.DataFrame, catalog: pd.DataFrame, table: pd.DataFrame, b: float):
    """One row per M >= 6 cell-week (validation and test): rank of the cell among the 136
    cells of that week under each model (1 = highest forecast; ranks of P4 and of the
    converted P6 are identical because the conversion is monotone; tied cells get their
    average rank, which matters for the nearly flat direct climatology)."""
    df = pred.copy()
    keys = list(MODELS.values()) + [DIRECT]
    for key in keys:
        col = f"p_{key}" if key != DIRECT else "p6_direct"
        df[f"rank_{key}"] = df.groupby("week")[col].rank(ascending=False, method="average")
    pos = df[df.y6 == 1].copy()
    ev = catalog[catalog.mag >= 6.0 - EPS]
    ev = build_table_mod.assign_cells(ev)
    _, n_lon = build_table_mod.grid_shape()
    ev = ev.assign(cell=ev.i_lat * n_lon + ev.i_lon)
    decl_path = PROCESSED_DIR / "catalog_declustered.parquet"
    main_ids = None
    if decl_path.exists():
        decl = pd.read_parquet(decl_path)
        main_ids = set(decl.event_id[decl.is_mainshock.fillna(False).astype(bool)])
    rows = []
    for r in pos.itertuples():
        e = ev[(ev.cell == r.cell) & (ev.time >= r.week)
               & (ev.time < r.week + pd.Timedelta(days=HORIZON_DAYS))].sort_values("mag")
        big = e.iloc[-1]
        row = {"period": r.period, "week": r.week.date(), "cell": r.cell,
               "event_time": big.time, "event_lat": big.lat, "event_lon": big.lon,
               "max_mag": big.mag, "n_m6_events": len(e)}
        if main_ids is not None:
            row["any_m6_mainshock"] = bool(e.event_id.isin(main_ids).any())
        row["n_cells_in_week"] = int((df.week == r.week).sum())
        for key in keys:
            row[f"rank_{key}"] = float(getattr(r, f"rank_{key}"))
        for key in MODELS.values():
            row[f"p4_{key}"] = getattr(r, f"p_{key}")
            row[f"p6_{key}"] = float(scale_probability(getattr(r, f"p_{key}"), b, 6.0))
        row["p6_direct"] = r.p6_direct
        rows.append(row)
    out = pd.DataFrame(rows)
    feats = table[["cell", "week", "n7", "mmax30"]].assign(week=table.week.dt.date)
    return out.merge(feats, on=["cell", "week"], how="left").rename(
        columns={"n7": "prior_n7", "mmax30": "prior_mmax30"})


# --------------------------------------------------------------------------- figures
def plot_counts(pred, b, b_m4, path):
    test = pred[pred.period == "test"]
    year = test.week.dt.year
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, m in zip(axes, M_TARGETS):
        t = mtag(m)
        years = np.sort(year.unique())
        x = np.arange(len(years))
        keys = list(MODELS.values()) + [DIRECT]
        width = 0.8 / (len(keys) + 1)
        obs = test.groupby(year)[f"y{t}"].sum().reindex(years)
        for i, key in enumerate(keys):
            exp = test.groupby(year)[f"p{t}_{key if key != DIRECT else 'direct'}"].sum()
            ax.bar(x + (i - len(keys) / 2) * width, exp.reindex(years), width,
                   color=COLORS[key], label=f"Expected: {LABELS[key]}")
        ax.bar(x + (len(keys) - len(keys) / 2) * width, obs, width, color="black",
               label="Observed")
        alt = test.groupby(year).p_logistic_regression.apply(
            lambda p: scale_probability(p.to_numpy(), b_m4, m).sum()).reindex(years)
        ax.plot(x - 0.5 * width, alt, "D", ms=6, mfc="white", mec=COLORS["logistic_regression"],
                mew=1.5, label=f"Expected: Logistic regression, b = {b_m4:.2f} (M >= 4 events)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{y}*" if y == years[-1] else str(y) for y in years])
        ax.set_ylabel(f"Cell-weeks with M >= {m:.0f}")
        n_obs, n_exp = int(test[f"y{t}"].sum()), test[f"p{t}_climatology"].sum()
        ax.set_title(f"M >= {m:.0f}: observed {n_obs}, expected {n_exp:.1f} (climatology)")
        ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Test period: expected vs observed number of cell-weeks with a large "
                 f"earthquake (GR scaling, b = {b:.2f} from 2005-2015; * = partial year)")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


QUANTILE_EDGES = [0, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0]


def plot_reliability_m5(pred, path):
    """Observed frequency vs mean forecast in forecast-quantile bins (finer at the top),
    with Jeffreys 95% intervals and the number of events in each bin."""
    test = pred[pred.period == "test"]
    y = test.y5.to_numpy()
    keys = list(MODELS.values()) + [DIRECT]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4.3), sharey=True)
    lo_all, hi_all = 1.0, 0.0
    tabs = {}
    for key in keys:
        p = test[f"p5_{key if key != DIRECT else 'direct'}"].to_numpy()
        r = pd.Series(p).rank(method="first", pct=True).to_numpy()
        b = np.digitize(r, QUANTILE_EDGES[1:-1], right=True)
        tab = pd.DataFrame({"y": y, "p": p, "bin": b}).groupby("bin").agg(
            mean_forecast=("p", "mean"), k=("y", "sum"), n=("y", "size"))
        tab["observed"] = tab.k / tab.n
        tab["lo"] = beta.ppf(0.025, tab.k + 0.5, tab.n - tab.k + 0.5)
        tab["hi"] = beta.ppf(0.975, tab.k + 0.5, tab.n - tab.k + 0.5)
        tabs[key] = tab
        lo_all = min(lo_all, tab.mean_forecast.min(), tab.lo[tab.lo > 0].min())
        hi_all = max(hi_all, tab.mean_forecast.max(), tab.hi.max())
    lims = (lo_all / 2, hi_all * 1.5)
    for ax, key in zip(axes, keys):
        tab = tabs[key]
        obs_plot = tab.observed.where(tab.k > 0, lims[0])
        ax.errorbar(tab.mean_forecast, obs_plot,
                    yerr=[np.maximum(obs_plot - tab.lo.clip(lower=lims[0]), 0),
                          np.maximum(tab.hi - obs_plot, 0)],
                    fmt="o", color=COLORS[key], capsize=3)
        for r in tab.itertuples():
            ax.annotate(f"{r.k}/{r.n}", (r.mean_forecast, obs_plot[r.Index]),
                        textcoords="offset points", xytext=(4, -10), fontsize=7)
        ax.plot(lims, lims, "k--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Mean forecast P(M >= 5)")
        ax.set_title(f"{LABELS[key]}\n{int(y.sum())} events in {len(y)} cell-weeks", fontsize=10)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Observed frequency")
    fig.suptitle("Test period reliability of P(M >= 5); bins = forecast quantiles "
                 "0-50-80-90-95-98-100%, labels = events/cell-weeks, bars = 95% interval",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_direct_vs_scaled(pred, b, path):
    """Per-cell weekly M >= 5 probability: GR-scaled M >= 4 climatology vs the direct
    M >= 5 climatology (both fit on 2005-2019, as used for the test rows), size = test
    M >= 5 cell-weeks."""
    test = pred[pred.period == "test"]
    g = test.groupby("cell").agg(scaled=("p5_climatology", "first"),
                                 direct=("p5_direct", "first"), obs=("y5", "mean"),
                                 k=("y5", "sum"))
    fig, ax = plt.subplots(figsize=(5.8, 5.5))
    ax.scatter(g.scaled, g.direct, s=12 + 25 * g.k.astype(float), alpha=0.6, color="#1f5fa8",
               edgecolor="k", lw=0.4)
    lims = (min(g.scaled.min(), g.direct.min()) / 1.5, max(g.scaled.max(), g.direct.max()) * 1.5)
    ax.plot(lims, lims, "k--", lw=1, label="Equal")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(f"GR-scaled M >= 4 climatology (b = {b:.2f})")
    ax.set_ylabel("Direct M >= 5 climatology")
    ax.set_title("Weekly P(M >= 5) per cell (fit 2005-2019)\n"
                 "marker size = test-period M >= 5 cell-weeks", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    started = time.time()
    catalog = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    pred = load_predictions()
    active = sorted(table.cell.unique())
    end_test = pred.week.max() + pd.Timedelta(days=HORIZON_DAYS)
    PERIODS["test"] = (TEST_START, end_test)

    # 1. b-value
    bt = b_value_table(catalog, end_test)
    bt.to_csv(RESULTS_DIR / "large_magnitude_b_value.csv", index=False, float_format="%.4f")
    b0 = float(bt.loc[bt.used_for_scaling, "b"].iloc[0])
    b_m4 = float(bt.loc[(bt.period == "train") & (bt.mc == TARGET_MAG), "b"].iloc[0])
    print("b-value (Aki-Utsu):")
    print(bt.round(3).to_string(index=False))
    print(f"-> b = {b0:.3f} (2005-2015, M >= {FEATURE_MC}) is the main conversion")
    # Main case and its sensitivity, plus two choices fixed before looking at the test
    # period: b of the 2005-2015 M >= 4 events (the magnitude range the conversion
    # extrapolates from) and the textbook value b = 1.
    b_cases = {"b": b0, "b-0.1": b0 - 0.1, "b+0.1": b0 + 0.1, "b_m4": b_m4, "b_1.0": 1.0}

    # 2. targets
    for m in M_TARGETS:
        t = mtag(m)
        pred[f"y{t}"] = weekly_targets(catalog, pred, m)
        table[f"y{t}"] = weekly_targets(catalog, table, m)
    assert (weekly_targets(catalog, pred, TARGET_MAG) == pred.y.to_numpy()).all()

    # 3. converted and direct forecasts (central b)
    for m in M_TARGETS:
        t = mtag(m)
        for key, p in converted(pred, b0, m).items():
            pred[f"p{t}_{key}"] = p
        pred[f"p{t}_direct"] = direct_climatology(table, pred, f"y{t}")

    # 4. evaluation
    train, _, _ = time_split(table)
    clim_train = predict_climatology(fit_climatology(train), train)   # in-sample check
    results = []
    n_events = {}
    for case, b in b_cases.items():
        for m in [TARGET_MAG] + M_TARGETS:
            if m == TARGET_MAG and case != "b":
                continue
            t = mtag(m)
            # training period, in-sample climatology only (checks the conversion itself)
            y_tr = train.y.to_numpy() if m == TARGET_MAG else train[f"y{t}"].to_numpy()
            p_tr = scale_probability(clim_train, b, m)
            for row in evaluate_set(y_tr, {REF: p_tr}, train.week, False):
                results.append({"period": "train_in_sample", "magnitude": m, "b_case": case,
                                "b": b, **row})
            for period in ["valid", "test"]:
                sub = pred[pred.period == period]
                y = sub.y.to_numpy() if m == TARGET_MAG else sub[f"y{t}"].to_numpy()
                fc = {key: scale_probability(sub[f"p_{key}"].to_numpy(), b, m)
                      for key in MODELS.values()}
                if m != TARGET_MAG:
                    fc[DIRECT] = sub[f"p{t}_direct"].to_numpy()
                if (period, m) not in n_events:
                    n_events[(period, m)] = events_in_active_cells(catalog, active, m,
                                                                   *PERIODS[period])
                for row in evaluate_set(y, fc, sub.week, case in BOOT_CASES):
                    results.append({"period": period, "magnitude": m, "b_case": case, "b": b,
                                    "n_events": n_events[(period, m)], **row})
    res = pd.DataFrame(results)
    res["model"] = res.model.map(LABELS)
    cols = ["period", "magnitude", "b_case", "b", "model", "n_rows", "n_weeks", "n_events",
            "n_obs", "n_exp", "n_low", "n_high", "delta1", "delta2", "n_verdict",
            "obs_exp_ratio", "brier",
            "bss", "bss_ci_low", "bss_ci_high", "ig_per_event_bits", "ig_ci_low", "ig_ci_high",
            "prob_gain", "roc_auc", "mean_forecast"]
    res = res[cols]
    res.to_csv(RESULTS_DIR / "large_magnitude_results.csv", index=False, float_format="%.5g")
    show = ["period", "magnitude", "model", "n_events", "n_obs", "n_exp", "n_low", "n_high",
            "n_verdict", "bss", "bss_ci_low", "bss_ci_high", "ig_per_event_bits", "ig_ci_low",
            "ig_ci_high", "roc_auc"]
    pd.set_option("display.width", 250)
    for case in BOOT_CASES:
        print(f"\nb case {case} (b = {b_cases[case]:.3f}):")
        print(res[res.b_case == case][show].round(3).to_string(index=False))
    print("\nOther b cases (counts only):")
    print(res[~res.b_case.isin(BOOT_CASES)]
          [["period", "magnitude", "b_case", "model", "n_obs", "n_exp", "n_low", "n_high",
            "n_verdict", "bss", "ig_per_event_bits"]].round(3).to_string(index=False))

    # 5. M >= 6 ranks
    ranks = m6_ranks(pred, catalog, table, b0)
    ranks.to_csv(RESULTS_DIR / "large_magnitude_m6_ranks.csv", index=False, float_format="%.5g")
    print("\nM >= 6 cell-weeks, rank among the cells of the week (1 = highest):")
    print(ranks[["period", "week", "cell", "max_mag", "rank_climatology",
                 "rank_logistic_regression", "rank_gradient_boosting", "rank_etas",
                 "rank_climatology_direct", "prior_mmax30"]].to_string(index=False))

    # predictions file and figures
    keep = ["week", "cell", "period", "y5", "y6"] + [
        f"p{mtag(m)}_{key}" for m in M_TARGETS for key in list(MODELS.values()) + ["direct"]]
    out = pred[keep].rename(columns={f"p{mtag(m)}_direct": f"p{mtag(m)}_{DIRECT}"
                                     for m in M_TARGETS})
    out.to_parquet(PROCESSED_DIR / "large_magnitude_predictions.parquet", index=False)
    plot_counts(pred, b0, b_m4, FIGURES_DIR / "27_large_magnitude_counts.png")
    plot_reliability_m5(pred, FIGURES_DIR / "27_large_magnitude_reliability.png")
    plot_direct_vs_scaled(pred, b0, FIGURES_DIR / "27_direct_vs_scaled_climatology.png")
    print(f"\nDone in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
