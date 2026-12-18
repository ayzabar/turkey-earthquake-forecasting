"""Step 22: CSEP consistency tests (N, L, S) and comparison tests (T, W) on the test period.

Why: the earthquake-forecasting community (CSEP) does not stop at skill scores; it asks
whether a forecast is CONSISTENT with what happened (right number of events, right
likelihood, right places), and compares forecasts with the T- and W-tests of Rhoades et
al. (2011). Here the frozen test-period forecasts (2020-) are put through these tests,
adapted to our Bernoulli cell-week forecasts (see csep.py). Nothing is refitted.

Evaluation units (as CSEP does for repeated forecasts):
  whole test period, each calendar year, and every single week (then we report the share
  of weeks in which the N-, L- and S-tests reject, against the nominal rate).
Targets: raw y (all M >= 4) for all models; mainshock-only y_main for the models that
have forecasts made for that target (suffix __main; there is no raw-ETAS forecast for
y_main, so ETAS is skipped there; the ETAS-based forecast for y_main is "Etas calibrated").

Inputs:
  data/processed/test_predictions.parquet, pred_baselines.parquet, pred_etas.parquet,
  data/processed/pred_hybrid.parquet, results/bootstrap_ci.csv
Outputs:
  results/csep_results.csv   target, model, unit, N/L/S test results; weekly summary rows
  results/csep_ttest.csv     T/W-test vs Climatology and vs ETAS + block-bootstrap comparison
  results/figures/23_csep_ntest_weekly.png, 23_csep_summary.png,
  results/figures/23_csep_summary_mainshock.png, 23_csep_weekly_rejection.png

Run from src/:  ../.venv/bin/python 22_csep_tests.py   (about 2 minutes)
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, SEED
from csep import (ALPHA, l_test, l_test_batch, n_test, n_test_batch, s_test, s_test_batch,
                  s_test_bernoulli, t_w_test)

N_SIM_L = 5000        # simulations for the L-test (whole period, years)
N_SIM_S = 10000       # simulations for the S-test (whole period, years)
N_SIM_SB = 5000       # simulations for the exact Bernoulli S-test (whole period, years)
N_SIM_WEEK = 1000     # simulations per week for the weekly L- and S-tests
BOOT_BLOCK = 4        # block length of the bootstrap rows we compare with

# display name -> column (names match results/bootstrap_ci.csv)
MODELS = {"Climatology": "p_climatology",
          "Logistic regression": "p_logistic_regression",
          "Gradient boosting": "p_gradient_boosting",
          "ETAS": "p_etas",
          "Etas calibrated": "p_etas_calibrated",
          "Lr calibrated": "p_lr_calibrated",
          "Hybrid lr": "p_hybrid_lr",
          "Hybrid blend": "p_hybrid_blend"}
NO_MAINSHOCK_FORECAST = ["ETAS"]
TARGETS = {"raw": "y", "mainshock": "y_main"}


# --------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    keys = ["week", "cell"]
    tp = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet").query("period == 'test'")
    etas = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet").query("period == 'test'")
    hyb = pd.read_parquet(PROCESSED_DIR / "pred_hybrid.parquet").query("period == 'test'")
    main_cols = [c for c in base.columns if c.endswith("__main")]
    df = (tp[keys + ["y", "p_climatology", "p_logistic_regression", "p_gradient_boosting"]]
          .merge(base[keys + ["y", "y_main"] + main_cols], on=keys, suffixes=("", "_base"))
          .merge(etas[keys + ["p_etas", "y"]], on=keys, suffixes=("", "_etas"))
          .merge(hyb.drop(columns="period"), on=keys))
    assert len(df) == len(tp), "forecast tables do not cover the same cell-weeks"
    assert (df.y == df.y_base).all() and (df.y == df.y_etas).all()
    assert (df.y_main <= df.y).all()
    return df.drop(columns=["y_base", "y_etas"]).sort_values(keys).reset_index(drop=True)


def model_columns(target: str) -> dict:
    if target == "raw":
        return dict(MODELS)
    return {m: c + "__main" for m, c in MODELS.items() if m not in NO_MAINSHOCK_FORECAST}


def grid(df, col):
    """weeks x cells array of a column (the test table is a complete grid)."""
    return df.pivot(index="week", columns="cell", values=col).to_numpy()


# --------------------------------------------------------------------------- tests
def period_tests(df, target, models) -> list:
    """N, L and S tests for the whole test period and for each calendar year."""
    ycol = TARGETS[target]
    units = [("2020-2026 (all)", "period", df)]
    units += [(str(yr), "year", g) for yr, g in df.groupby(df.week.dt.year)]
    rows = []
    for name, col in models.items():
        for unit, utype, g in units:
            y, p = g[ycol].to_numpy(), g[col].to_numpy()
            row = {"target": target, "model": name, "unit": unit, "unit_type": utype,
                   "n_weeks": g.week.nunique()}
            row.update(n_test(y, p))
            row.update(l_test(y, p, n_sim=N_SIM_L, seed=SEED))
            row.update(s_test(y, p, g.cell.to_numpy(), n_sim=N_SIM_S, seed=SEED))
            row.update(s_test_bernoulli(y, p, g.cell.to_numpy(), n_sim=N_SIM_SB, seed=SEED))
            rows.append(row)
    return rows


def weekly_tests(df, target, models):
    """Every week is one forecast: N, L and S test per week, summarised as rejection rates.
    Also returns the per-week N-test arrays (for the time-series figure)."""
    ycol = TARGETS[target]
    weeks = np.sort(df.week.unique())
    y = grid(df, ycol)
    rows, series = [], {}
    for name, col in models.items():
        p = grid(df, col)
        nb = n_test_batch(y, p)
        gamma = l_test_batch(y, p, n_sim=N_SIM_WEEK, seed=SEED)
        zeta = s_test_batch(y, p, n_sim=N_SIM_WEEK, seed=SEED)
        has_ev = nb["n_obs"] > 0
        many, few = nb["delta1"] < ALPHA, nb["delta2"] < ALPHA
        rows.append({"target": target, "model": name, "unit": "weekly", "unit_type": "weekly",
                     "n_weeks": len(weeks), "n_obs": int(nb["n_obs"].sum()),
                     "n_exp": float(nb["n_exp"].sum()),
                     "weeks_with_events": int(has_ev.sum()),
                     "frac_n_too_many": many.mean(), "frac_n_too_few": few.mean(),
                     "frac_n_rejected": (many | few).mean(),
                     "expected_frac_too_many": nb["size_too_many"].mean(),
                     "expected_frac_too_few": nb["size_too_few"].mean(),
                     "frac_l_rejected": (gamma < ALPHA).mean(),
                     "frac_s_rejected": (zeta[has_ev] < ALPHA).mean(),
                     "nominal_n": 2 * ALPHA, "nominal_l_s": ALPHA})
        series[name] = {"week": pd.to_datetime(weeks), **nb}
    return rows, series


def comparison_tests(df, target, models) -> pd.DataFrame:
    """T/W tests of every model against Climatology and (raw target) against ETAS."""
    ycol = TARGETS[target]
    y = df[ycol].to_numpy()
    refs = ["Climatology"] + (["ETAS"] if "ETAS" in models else [])
    rows = []
    for ref in refs:
        for name in models:
            if name == ref or (ref == "ETAS" and name == "Climatology"):
                continue
            res = t_w_test(y, df[models[name]].to_numpy(), df[models[ref]].to_numpy())
            rows.append({"target": target, "model_a": name, "model_b": ref, **res})
    return pd.DataFrame(rows)


def conclusion(low, high):
    return "A better" if low > 0 else "B better" if high < 0 else "no difference"


def add_bootstrap(tt: pd.DataFrame) -> pd.DataFrame:
    """Joins the 4-week block-bootstrap rows of results/bootstrap_ci.csv (same metric:
    information gain per event in bits) and compares the conclusions at the 5 % level."""
    boot = pd.read_csv(RESULTS_DIR / "bootstrap_ci.csv")
    boot = boot[(boot.period == "test") & (boot.block_weeks == BOOT_BLOCK)
                & (boot.kind == "difference") & (boot.metric == "ig_per_event_bits")]
    out = []
    for _, r in tt.iterrows():
        sub = boot[boot.scenario == r.target].set_index("name")
        fwd, rev = f"{r.model_a} - {r.model_b}", f"{r.model_b} - {r.model_a}"
        b = {}
        if fwd in sub.index:
            s = sub.loc[fwd]
            b = {"boot_ig_bits": s.estimate, "boot_ci_low": s.ci_low, "boot_ci_high": s.ci_high,
                 "boot_sd_bits": s.boot_sd, "boot_p_a_not_better": s.p_le0}
        elif rev in sub.index:  # stored as B - A: flip the sign
            s = sub.loc[rev]
            b = {"boot_ig_bits": -s.estimate, "boot_ci_low": -s.ci_high, "boot_ci_high": -s.ci_low,
                 "boot_sd_bits": s.boot_sd, "boot_p_a_not_better": 1 - s.p_le0}
        row = r.to_dict()
        half = 1.959964 * r.se_bits  # normal 95 % interval of the T-test
        row["t_ci_low"], row["t_ci_high"] = r.ig_per_event_bits - half, r.ig_per_event_bits + half
        row["t_conclusion"] = ("A better" if r.t_p_two_sided < 0.05 and r.ig_per_event_bits > 0
                               else "B better" if r.t_p_two_sided < 0.05 else "no difference")
        row["w_conclusion"] = ("A better" if r.w_p_two_sided < 0.05 and r.median_gain_bits > 0
                               else "B better" if r.w_p_two_sided < 0.05 else "no difference")
        if b:
            row.update(b)
            row["boot_conclusion"] = conclusion(b["boot_ci_low"], b["boot_ci_high"])
            row["sd_ratio_boot_over_t"] = b["boot_sd_bits"] / r.se_bits
            row["t_agrees_with_boot"] = row["t_conclusion"] == row["boot_conclusion"]
            row["w_agrees_with_boot"] = row["w_conclusion"] == row["boot_conclusion"]
        else:
            row["boot_conclusion"] = "not in bootstrap_ci.csv"
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- figures
def plot_weekly(series, path):
    names = list(series)
    fig, axes = plt.subplots(len(names), 2, figsize=(14, 2.0 * len(names) + 1), sharey="row",
                             gridspec_kw={"width_ratios": [3, 1.3]})
    quake = pd.Timestamp("2023-02-06")
    for i, name in enumerate(names):
        s = series[name]
        wk, obs = s["week"], s["n_obs"]
        many, few = s["delta1"] < ALPHA, s["delta2"] < ALPHA
        for j, ax in enumerate(axes[i]):
            ax.fill_between(wk, s["n_low"], s["n_high"], step="mid", color="tab:blue", alpha=0.25,
                            lw=0, label="forecast 95% interval")
            ax.plot(wk, s["n_exp"], color="tab:blue", lw=0.8, label="forecast mean")
            ok = ~(many | few)
            ax.plot(wk[ok], obs[ok], "o", ms=2.2, color="0.2", label="observed (inside)")
            ax.plot(wk[many], obs[many], "^", ms=3.5, color="tab:red", label="observed too many")
            ax.plot(wk[few], obs[few], "v", ms=3.5, color="tab:orange", label="observed too few")
            ax.axvline(quake, color="tab:red", lw=0.6, ls="--")
            if j == 0:
                ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"),
                           color="gold", alpha=0.15, lw=0)
                ax.set_ylabel("positive\ncells / week", fontsize=8)
                ax.set_title(f"{name}: N-test rejects {(many | few).mean():.1%} of weeks "
                             f"(too many {many.mean():.1%}, too few {few.mean():.1%})",
                             fontsize=9, loc="left")
            else:
                ax.set_xlim(pd.Timestamp("2022-12-01"), pd.Timestamp("2024-01-15"))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
                ax.set_title("zoom: 2023 (Kahramanmaras 6 Feb, dashed)", fontsize=8, loc="left")
            ax.set_ylim(-0.5, max(obs.max(), s["n_high"].max()) + 1.5)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left")
    fig.suptitle("Weekly N-test on the test period (raw target, all M>=4): observed number of "
                 "positive cell-weeks vs the forecast's 95% interval", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(res, target, path):
    """Table-style figure: rows = models, columns = evaluation units, one panel per test."""
    sub = res[(res.target == target) & (res.unit_type != "weekly")]
    models = list(dict.fromkeys(sub.model))
    units = list(dict.fromkeys(sub.unit))
    cmap = ListedColormap(["#4daf4a", "#e41a1c", "#ff7f00"])  # pass, reject/too many, too few
    panels = [("N-test: delta1 = P(N >= N_obs)", "delta1"), ("L-test: gamma", "gamma"),
              ("S-test (CSEP, multinomial): zeta", "zeta"),
              ("S-test (exact Bernoulli check): zeta", "zeta_bern")]
    fig, axes = plt.subplots(1, 4, figsize=(21, 0.45 * len(models) + 2.2))
    for ax, (title, col) in zip(axes, panels):
        val = sub.pivot(index="model", columns="unit", values=col).loc[models, units]
        if col == "delta1":
            verdict = sub.pivot(index="model", columns="unit", values="n_verdict").loc[models, units]
            code = verdict.replace({"pass": 0, "too_many": 1, "too_few": 2}).astype(float)
        else:
            code = (val < ALPHA).astype(float)
        ax.imshow(code.to_numpy(), cmap=cmap, vmin=0, vmax=2, aspect="auto", alpha=0.75)
        for i in range(len(models)):
            for j in range(len(units)):
                v = val.iat[i, j]
                ax.text(j, i, "n/a" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}"),
                        ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(units)), [u.replace(" (all)", "\n(all)") for u in units],
                      fontsize=8)
        ax.set_yticks(range(len(models)), models if ax is axes[0] else [], fontsize=8)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"CSEP consistency tests, test period, {target} target. Green = consistent; "
                 f"red = rejected (N-test: more events than forecast); orange = fewer events "
                 f"than forecast. Critical level 0.025 per side.", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weekly_rejection(res, path):
    w = res[res.unit_type == "weekly"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    for ax, target in zip(axes, TARGETS):
        s = w[w.target == target].set_index("model")
        x = np.arange(len(s))
        ax.bar(x - 0.3, s.frac_n_too_many, 0.2, color="tab:red", label="N-test: too many")
        ax.bar(x - 0.1, s.frac_n_too_few, 0.2, color="tab:orange", label="N-test: too few")
        ax.bar(x + 0.1, s.frac_l_rejected, 0.2, color="tab:purple", label="L-test")
        ax.bar(x + 0.3, s.frac_s_rejected, 0.2, color="tab:green", label="S-test (weeks with events)")
        ax.scatter(x - 0.3, s.expected_frac_too_many, marker="_", s=120, color="k", zorder=3,
                   label="rate expected if forecast true (N-test)")
        ax.scatter(x - 0.1, s.expected_frac_too_few, marker="_", s=120, color="k", zorder=3)
        ax.axhline(ALPHA, color="0.4", ls="--", lw=0.8, label="nominal 2.5% per side")
        ax.set_xticks(x, s.index, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{target} target: share of test weeks rejected", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("fraction of weeks")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    df = load()
    print(f"Test table: {len(df):,} cell-weeks, {df.week.nunique()} weeks, "
          f"{df.cell.nunique()} cells; positives y={df.y.sum()}, y_main={df.y_main.sum()}")
    print(f"Skipped for the mainshock target (no forecast made for y_main): "
          f"{', '.join(NO_MAINSHOCK_FORECAST)}")

    rows, tts, weekly_series = [], [], None
    for target in TARGETS:
        models = model_columns(target)
        rows += period_tests(df, target, models)
        wrows, series = weekly_tests(df, target, models)
        rows += wrows
        if target == "raw":
            weekly_series = series
        tts.append(comparison_tests(df, target, models))
        print(f"  {target}: done ({time.time() - t0:.0f} s)")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "csep_results.csv", index=False)
    tt = add_bootstrap(pd.concat(tts, ignore_index=True))
    tt.to_csv(RESULTS_DIR / "csep_ttest.csv", index=False)

    plot_weekly(weekly_series, FIGURES_DIR / "23_csep_ntest_weekly.png")
    plot_summary(res, "raw", FIGURES_DIR / "23_csep_summary.png")
    plot_summary(res, "mainshock", FIGURES_DIR / "23_csep_summary_mainshock.png")
    plot_weekly_rejection(res, FIGURES_DIR / "23_csep_weekly_rejection.png")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    whole = res[res.unit_type == "period"]
    print("\nWhole test period:")
    print(whole[["target", "model", "n_obs", "n_exp", "n_low", "n_high", "delta1", "delta2",
                 "n_verdict", "gamma", "l_verdict", "zeta", "s_verdict", "zeta_bern"]]
          .round(4).to_string(index=False))
    yr = res[res.unit_type == "year"]
    print("\nN-test verdict by year:")
    print(yr.pivot_table(index=["target", "model"], columns="unit", values="n_verdict",
                         aggfunc="first").to_string())
    print("\nWeekly rejection rates:")
    print(res[res.unit_type == "weekly"][
        ["target", "model", "frac_n_too_many", "frac_n_too_few", "expected_frac_too_many",
         "expected_frac_too_few", "frac_l_rejected", "frac_s_rejected"]]
          .round(3).to_string(index=False))
    print("\nT/W tests (information gain per positive cell-week, bits):")
    print(tt[["target", "model_a", "model_b", "ig_per_event_bits", "se_bits", "t_stat",
              "t_p_two_sided", "w_p_two_sided", "t_conclusion", "w_conclusion",
              "boot_ig_bits", "boot_sd_bits", "boot_conclusion", "t_agrees_with_boot"]]
          .round(4).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
