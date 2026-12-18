"""Step 19: Synthetic ETAS catalogs - the same forecasting experiment in a world where
the truth is known.

Question: is the picture on the real data (ML beats climatology on the raw target,
test BSS ~ 0.10; no skill on the mainshock target, BSS ~ 0) what one expects in a world
where earthquakes cluster ONLY as ETAS says and mainshocks (background events) are a
pure Poisson process, i.e. unpredictable by construction?

1. Simulation (src/etas_simulation.py): N_CATALOGS independent catalogs from the ETAS
   model fitted on 2005-2019 (results/etas_params.json, fit "train_valid": parameters,
   b-value) with the same background map as that fit (Gardner-Knopoff mainshocks of
   2005-2019, 20 km smoothing, see 10_etas.background_map). Simulated from 1990-01-01
   (warm-up) to 2026-12-17; events from 1998-01-01 are kept, the same span as the real
   catalog. Magnitudes: truncated Gutenberg-Richter, Mc = 3.2, m_max = 8.0, 0.1 bins.
   Every event carries its true parent, so the true mainshocks are known.
2. Per catalog, exactly the real pipeline:
   * table from 03_build_table.build_table, restricted to the SAME active cells as the
     real table (comparability), saved nowhere (the real table is not touched);
   * targets: raw y (M >= 4 in the cell-week), mainshock_gk (M >= 4 Gardner-Knopoff
     mainshock, as in 09_declustered.py) and mainshock_true (M >= 4 background event,
     i.e. an event without a parent - only known in a synthetic catalog);
   * climatology, logistic regression and gradient boosting with the frozen
     hyperparameters (results/selected_params.json), fitted on train + validation
     (2005-2019), evaluated on test (2020+) - 09_declustered.fit_and_score. The same is
     repeated for validation (fit on train, evaluate on 2016-2019) as a second
     comparison: the real test period is dominated by the 2023 Kahramanmaras sequence;
   * ETAS oracle: the TRUE parameters, background map and b with the true (synthetic)
     history, through 10_etas.forecast: P = 1 - exp(-N_4). This is the first-order
     forecast (aftershocks of events inside the forecast week are not counted), so it is
     a near-optimal, not exactly optimal, forecast for the raw target. "ETAS oracle
     background only" (mu * u, no triggering) is the exact optimal forecast for the
     mainshock_true target, because background events are Poisson by construction.
3. Real-data rows for comparison: results/test_results.csv, declustered_results.csv,
   etas_results.csv (test and validation; the real ETAS is the FITTED model, not an
   oracle).

Inputs:
  data/processed/catalog_clean.parquet, data/processed/table.parquet,
  results/etas_params.json, results/selected_params.json,
  results/test_results.csv, results/declustered_results.csv, results/etas_results.csv
Outputs:
  data/processed/synthetic/syn_<k>.parquet   synthetic catalogs (time, lat, lon, mag,
                                             event_id, parent_id, generation, is_background)
  results/synthetic_results.csv              catalog x period x model x target metrics
  results/synthetic_catalog_summary.csv      per catalog: yearly counts, b, largest events,
                                             week-to-week clustering of the target
  results/figures/20_synthetic_vs_real.png
  results/figures/20_synthetic_catalog_example.png
  results/figures/20_gk_vs_true_mainshocks.png

Run (from src/):  ../.venv/bin/python 19_synthetic_catalog.py
"""
import importlib.util
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import etas
from config import (DOWNLOAD_END, FEATURE_MC, FIGURES_DIR, PROCESSED_DIR, REGION,
                    RESULTS_DIR, SEED, TARGET_MAG, TEST_START, TRAIN_START)
from declustering import gardner_knopoff, haversine_km
from etas_simulation import background_sampler, gr_magnitudes, simulate_etas
from evaluation import evaluate, time_split


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build_table_mod = load_script("build_table", "03_build_table.py")
declustered_mod = load_script("declustered", "09_declustered.py")
etas_mod = load_script("etas_fit", "10_etas.py")

N_CATALOGS = 5
SIM_START, KEEP_FROM = pd.Timestamp("1990-01-01"), pd.Timestamp("1998-01-01")
M_MAX, DM = 8.0, 0.1
EPS = 1e-9
SYN_DIR = PROCESSED_DIR / "synthetic"
TARGETS = {"raw": "y", "mainshock_gk": "y_main_gk", "mainshock_true": "y_main_true"}
MAG_BINS = [4.0, 4.5, 5.0, 5.5, 9.0]


# ----------------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------------
def simulate_catalog(k, par, b, bg):
    """Synthetic catalog k as a DataFrame in the format of catalog_clean.parquet
    (plus parent_id, generation, is_background)."""
    t_end = float((pd.Timestamp(DOWNLOAD_END) - SIM_START) / pd.Timedelta(days=1))
    sim = simulate_etas(par, b, background_sampler(bg), REGION, t_end, seed=SEED + k,
                        mc=FEATURE_MC, m_max=M_MAX, dm=DM)
    ids = np.array([f"syn{k}_{i:06d}" for i in range(len(sim))])
    cat = pd.DataFrame({
        "event_id": ids,
        "time": SIM_START + pd.to_timedelta(sim.t.to_numpy(), unit="D"),
        "lat": sim.lat.to_numpy(), "lon": sim.lon.to_numpy(), "mag": sim.mag.to_numpy(),
        "parent_id": np.where(sim.parent >= 0, ids[np.maximum(sim.parent, 0)], ""),
        "generation": sim.generation.to_numpy(),
        "is_background": (sim.parent < 0).to_numpy()})
    return cat[cat.time >= KEEP_FROM].reset_index(drop=True)


def catalog_summary(name, cat):
    """Yearly counts and magnitude statistics of a catalog (M >= Mc events)."""
    cat = cat[cat.mag >= FEATURE_MC - EPS]
    full = cat[(cat.time >= TRAIN_START) & (cat.time < "2026-01-01")]
    fit = cat[(cat.time >= TRAIN_START) & (cat.time < TEST_START)]
    n_years = 21.0
    top = cat[cat.time >= "2000-01-01"].mag.nlargest(3).to_numpy()
    # Size of the sequence of the largest event: M >= Mc events within 100 km, 1 year after
    big = cat.loc[cat[cat.time >= "2000-01-01"].mag.idxmax()]
    after = cat[(cat.time > big.time) & (cat.time < big.time + pd.Timedelta(days=365))]
    near = haversine_km(big.lat, big.lon, after.lat, after.lon) <= 100
    return {"catalog": name,
            "per_year_mc": len(full) / n_years,
            "per_year_m4": (full.mag >= TARGET_MAG - EPS).sum() / n_years,
            "cv_yearly_m4": full[full.mag >= TARGET_MAG - EPS].groupby(full.time.dt.year)
                            .size().pipe(lambda s: s.std() / s.mean()),
            "b_2005_2019": float(etas.b_value_aki(fit.mag, FEATURE_MC)),
            "n_m6_2000+": int((cat[cat.time >= "2000-01-01"].mag >= 6 - EPS).sum()),
            "max_mags_2000+": ", ".join(f"{m:.1f}" for m in top),
            "largest_seq_1yr_100km": int(near.sum())}


# ----------------------------------------------------------------------------------
# Experiment on one catalog
# ----------------------------------------------------------------------------------
def week_to_week_clustering(table):
    """P(y = 1 in the next week | y = 1 this week) in the same cell, its base rate and their
    ratio, over all cell-weeks from TRAIN_START. A direct measure of how clustered the
    target is, independent of any model."""
    t = table[table.week >= TRAIN_START].sort_values(["cell", "week"])
    y_next = t.groupby("cell").y.shift(-1)
    now = (t.y == 1) & y_next.notna()
    base, cond = t.y.mean(), y_next[now].mean()
    return {"p_positive": base, "p_next_given_positive": cond, "clustering_ratio": cond / base}


def build_synthetic_table(cat, active_cells):
    """03_build_table.build_table on a synthetic catalog, keeping the real table's active
    cells (by default build_table would pick the cells active in the synthetic catalog)."""
    return build_table_mod.build_table(cat, active_cells=active_cells)


def gk_vs_truth(cat):
    """Gardner-Knopoff labels (whole catalog, M >= Mc) vs the true background flag."""
    res = gardner_knopoff(cat)
    return cat.assign(is_mainshock_gk=res.is_mainshock.to_numpy())


def precision_recall(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    return (truth[pred].mean() if pred.any() else np.nan,
            pred[truth].mean() if truth.any() else np.nan)


def run_catalog(name, cat, par, b, bg, active_cells, params):
    """Table, targets, models and oracle for one synthetic catalog. Returns metric rows,
    GK statistics and the table (for checks)."""
    cat = gk_vs_truth(cat)
    table = build_synthetic_table(cat[["time", "lat", "lon", "mag"]], active_cells)
    big = cat[cat.mag >= TARGET_MAG - EPS]
    assert np.array_equal(declustered_mod.weekly_target(big, table), table.y.to_numpy())
    table["y_main_gk"] = declustered_mod.weekly_target(big[big.is_mainshock_gk], table)
    table["y_main_true"] = declustered_mod.weekly_target(big[big.is_background], table)

    train, valid, test = time_split(table)
    rows = []
    for period, fit_rows, ev_rows in [("test", pd.concat([train, valid]), test),
                                      ("validation", train, valid)]:
        _, p_oracle, p_oracle_bg = etas_mod.forecast(ev_rows, par, b, bg, cat)
        for target, col in TARGETS.items():
            _, fc, y = declustered_mod.fit_and_score(fit_rows, ev_rows, col, params)
            fc["ETAS oracle"], fc["ETAS oracle background only"] = p_oracle, p_oracle_bg
            for model, p in fc.items():
                rows.append({"catalog": name, "period": period, "model": model,
                             "target": target, **evaluate(y, p, fc["Climatology"]),
                             "n_rows": len(y)})

    # How well does Gardner-Knopoff find the true mainshocks?
    b05 = big[big.time >= TRAIN_START]
    gk = {"catalog": name}
    gk["event_precision"], gk["event_recall"] = precision_recall(b05.is_mainshock_gk,
                                                                 b05.is_background)
    gk["gk_share_m4"], gk["true_share_m4"] = b05.is_mainshock_gk.mean(), b05.is_background.mean()
    gk["row_precision_test"], gk["row_recall_test"] = precision_recall(test.y_main_gk,
                                                                       test.y_main_true)
    for lo, hi in zip(MAG_BINS[:-1], MAG_BINS[1:]):
        s = b05[(b05.mag >= lo - EPS) & (b05.mag < hi - EPS)]
        gk[f"precision_{lo}"], gk[f"recall_{lo}"] = precision_recall(s.is_mainshock_gk,
                                                                     s.is_background)
    return rows, gk, table


def real_rows():
    """Real-data rows (test: test_results.csv; validation raw and both mainshock rows:
    declustered_results.csv; ETAS: etas_results.csv) in the format of
    synthetic_results.csv."""
    out = []
    t = pd.read_csv(RESULTS_DIR / "test_results.csv")
    for _, r in t.iterrows():
        out.append({"catalog": "real", "period": "test", "model": r.model, "target": "raw",
                    "bss": r.bss, "roc_auc": r.roc_auc, "pr_auc": r.pr_auc,
                    "event_rate": r.event_rate, "mean_forecast": r.mean_forecast})
    d = pd.read_csv(RESULTS_DIR / "declustered_results.csv")
    d = d[((d.period == "validation") & (d.scenario == "raw")) | (d.scenario == "declustered")]
    for _, r in d.iterrows():
        out.append({"catalog": "real", "period": r.period, "model": r.model,
                    "target": "raw" if r.scenario == "raw" else "mainshock_gk",
                    "bss": r.bss, "roc_auc": r.roc_auc, "pr_auc": r.pr_auc,
                    "event_rate": r.event_rate, "n_rows": r.n_rows})
    e = pd.read_csv(RESULTS_DIR / "etas_results.csv")
    e = e[e.model.str.startswith("ETAS")]
    for _, r in e.iterrows():
        out.append({"catalog": "real", "period": r.period, "model": r.model,
                    "target": "raw" if r.target == "raw" else "mainshock_gk",
                    "bss": r.bss, "roc_auc": r.roc_auc, "pr_auc": r.pr_auc,
                    "event_rate": r.event_rate, "mean_forecast": r.mean_forecast,
                    "n_rows": r.n_rows})
    return out


# ----------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------
REAL_C, SYN_C = "#4C72B0", "#DD8452"
PLOT_MODELS = [("Logistic regression", "Logistic regression", "Logistic\nregression"),
               ("Gradient boosting", "Gradient boosting", "Gradient\nboosting"),
               ("ETAS", "ETAS oracle", "ETAS\n(real: fitted,\nsyn: oracle)"),
               ("ETAS background only", "ETAS oracle background only",
                "ETAS background\nonly (Poisson)")]
TARGET_TITLES = {"raw": "Raw target (all M≥4)",
                 "mainshock_gk": "Mainshock target (Gardner-Knopoff)",
                 "mainshock_true": "True mainshock target\n(background events; synthetic only)"}


def plot_bss(all_results, path, n_cat):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), sharey="row")
    for row, period, years in [(0, "test", "2020–2026"), (1, "validation", "2016–2019")]:
        results = all_results[all_results.period == period]
        plot_bss_row(axes[row], results, n_cat)
        axes[row, 0].set_ylabel(f"{period.capitalize()} BSS vs climatology ({years})")
    axes[0, 1].legend(fontsize=8, loc="upper right")
    for ax in axes.ravel():
        ax.margins(y=0.08)
    fig.suptitle("Real catalog vs synthetic ETAS catalogs (mainshocks Poisson by "
                 "construction): Brier skill score", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bss_row(axes, results, n_cat):
    x, w = np.arange(len(PLOT_MODELS)), 0.38
    syn = results[results.catalog != "real"]
    for ax, target in zip(axes, TARGETS):
        real_v, mean_v, lo_v, hi_v = [], [], [], []
        for real_name, syn_name, _ in PLOT_MODELS:
            r = results[(results.catalog == "real") & (results.target == target)
                        & (results.model == real_name)].bss
            real_v.append(r.iloc[0] if len(r) else np.nan)
            s = syn[(syn.target == target) & (syn.model == syn_name)].bss
            mean_v.append(s.mean())
            lo_v.append(s.mean() - s.min())
            hi_v.append(s.max() - s.mean())
        b1 = ax.bar(x - w / 2, real_v, w * 0.95, color=REAL_C, label="Real catalog")
        b2 = ax.bar(x + w / 2, mean_v, w * 0.95, color=SYN_C,
                    label=f"Synthetic ETAS (mean of {n_cat}, bar = min–max)")
        ax.errorbar(x + w / 2, mean_v, yerr=[lo_v, hi_v], fmt="none", ecolor="k", lw=1,
                    capsize=3)
        for bars, vals in [(b1, real_v), (b2, mean_v)]:
            ax.bar_label(bars, labels=[f"{v:.3f}" if np.isfinite(v) else "" for v in vals],
                         fontsize=7.5, padding=2)
        if target == "mainshock_true":
            ax.text(0.03, 0.97, "Real catalog: no equivalent (true parents unknown)",
                    transform=ax.transAxes, fontsize=8, va="top", color="0.4")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [m[2] for m in PLOT_MODELS], fontsize=8)
        ax.set_title(TARGET_TITLES[target], fontsize=10)
        ax.grid(axis="y", alpha=0.3)


def plot_example(real, syns, path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5),
                             gridspec_kw={"height_ratios": [1.3, 1]})
    for ax, (name, cat) in zip(axes[0], [("Real catalog (EMSC)", real),
                                         ("Synthetic ETAS catalog syn_1", syns[0])]):
        c = cat[(cat.time >= "2000-01-01") & (cat.mag >= TARGET_MAG - EPS)]
        ax.scatter(c.time, c.lon, s=2 * 3.0 ** (c.mag - 4), color="#4C72B0", alpha=0.5,
                   lw=0)
        bigs = c[c.mag >= 6.5 - EPS]
        ax.scatter(bigs.time, bigs.lon, s=60, facecolor="none", edgecolor="#C44E52", lw=1,
                   label="M≥6.5")
        ax.set_title(f"{name}: M≥4 events (size ∝ magnitude)", fontsize=10)
        ax.set_ylabel("Longitude (°E)")
        ax.set_ylim(REGION["lon_min"], REGION["lon_max"])
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
    years = np.arange(2000, 2026)
    for ax, mmin in zip(axes[1], [FEATURE_MC, TARGET_MAG]):
        count = lambda cat: (cat[cat.mag >= mmin - EPS].time.dt.year.value_counts()
                             .reindex(years, fill_value=0))
        for k, s in enumerate(syns):
            ax.plot(years, count(s), color=SYN_C, lw=1, alpha=0.7,
                    label="Synthetic (5 catalogs)" if k == 0 else None)
        ax.plot(years, count(real), color=REAL_C, lw=2, marker="o", ms=4, label="Real")
        ax.set_title(f"Events per year with M≥{mmin}", fontsize=10)
        ax.set_ylim(0, None)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gk(gk, path):
    labels = ["4.0–4.4", "4.5–4.9", "5.0–5.4", "≥5.5"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for metric, color, text in [("precision", "#4C72B0",
                                 "Precision: share of GK mainshocks that are true background"),
                                ("recall", "#DD8452",
                                 "Recall: share of true background events GK keeps")]:
        v = gk[[f"{metric}_{lo}" for lo in MAG_BINS[:-1]]].to_numpy(float)
        m = np.nanmean(v, axis=0)
        ax.errorbar(x, m, yerr=[m - np.nanmin(v, axis=0), np.nanmax(v, axis=0) - m],
                    color=color, marker="o", lw=2, capsize=3, label=text)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Magnitude (events 2005–2026)")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction")
    ax.set_title("Gardner-Knopoff vs true mainshocks in synthetic catalogs\n"
                 "(mean, bar = min–max over catalogs)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------
def main():
    t_start = time.time()
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    fit = json.load(open(RESULTS_DIR / "etas_params.json"))["fits"]["train_valid"]
    par, b = fit["params"], fit["b_value"]
    params = json.load(open(RESULTS_DIR / "selected_params.json"))
    real = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    cat_mc = real[real.mag >= FEATURE_MC - EPS].reset_index(drop=True)
    bg, n_main = etas_mod.background_map(cat_mc, TRAIN_START, TEST_START)
    real_table = pd.read_parquet(PROCESSED_DIR / "table.parquet", columns=["cell", "week", "y"])
    active = sorted(real_table.cell.unique())

    mags = gr_magnitudes(2_000_000, b, FEATURE_MC, M_MAX, DM, np.random.default_rng(SEED))
    n_mc = etas.productivity(mags - FEATURE_MC, par["K"], par["alpha"]).mean()
    print(f"ETAS parameters (fit 2005-2019): "
          + ", ".join(f"{k}={v:.4g}" for k, v in par.items()) + f", b={b:.3f}")
    print(f"Branching ratio: analytic (untruncated GR, continuous M) "
          f"{etas.branching_ratio(par, b):.3f}; simulated magnitudes (0.1 bins, "
          f"m_max {M_MAX}) {n_mc:.3f}  -> subcritical: {n_mc < 1}")
    for m in [6.0, 7.0, 7.8]:
        k_m = etas.productivity(m - FEATURE_MC, par["K"], par["alpha"])
        print(f"  ETAS M{m}: {k_m:.0f} direct aftershocks (M>={FEATURE_MC}), "
              f"~{k_m / (1 - n_mc):.0f} with all generations (ignoring region border)")
    print(f"Background map: {n_main} Gardner-Knopoff mainshocks of 2005-2019; "
          f"{len(active)} active cells from the real table")

    rows, gks, syns = real_rows(), [], []
    summaries = [{**catalog_summary("real", real), **week_to_week_clustering(real_table)}]
    for k in range(1, N_CATALOGS + 1):
        t0 = time.time()
        name = f"syn_{k}"
        cat = simulate_catalog(k, par, b, bg)
        cat.to_parquet(SYN_DIR / f"{name}.parquet")
        syns.append(cat)
        r, gk, table = run_catalog(name, cat, par, b, bg, active, params)
        summaries.append({**catalog_summary(name, cat), **week_to_week_clustering(table)})
        assert len(table) == len(real_table) and set(table.cell) == set(active)
        rows += r
        gks.append(gk)
        print(f"{name}: {len(cat):,} events since 1998 "
              f"({cat.is_background.mean():.1%} background), table {len(table):,} rows, "
              f"test positive rates y {table[table.week >= TEST_START].y.mean():.3%}, "
              f"y_main_gk {table[table.week >= TEST_START].y_main_gk.mean():.3%}, "
              f"y_main_true {table[table.week >= TEST_START].y_main_true.mean():.3%} "
              f"({time.time() - t0:.0f} s)")

    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS_DIR / "synthetic_catalog_summary.csv", index=False)
    print("\nCatalog comparison (M>=3.2; per-year counts over 2005-2025; b from 2005-2019):")
    print(summary.round(3).to_string(index=False))
    gk = pd.DataFrame(gks)
    print("\nGardner-Knopoff vs true background (M>=4, 2005+; rows = test cell-weeks):")
    print(gk.round(3).to_string(index=False))

    results = pd.DataFrame(rows)
    cols = ["catalog", "period", "model", "target", "bss", "roc_auc", "pr_auc", "event_rate",
            "mean_forecast", "brier", "n_rows"]
    results = results[cols]
    results.to_csv(RESULTS_DIR / "synthetic_results.csv", index=False)

    alias = {"ETAS oracle": "ETAS", "ETAS oracle background only": "ETAS background only"}
    keys = ["period", "target", "model"]
    syn = results[results.catalog != "real"]
    real_res = results[results.catalog == "real"].set_index(keys)
    for metric in ["bss", "roc_auc", "pr_auc"]:
        g = syn.groupby(keys)[metric]
        table = pd.DataFrame({"syn_mean": g.mean(), "syn_min": g.min(), "syn_max": g.max()})
        table["real"] = [real_res[metric].get((pe, tg, alias.get(md, md)), np.nan)
                         for pe, tg, md in table.index]
        print(f"\n{metric}: real vs synthetic (oracle rows: real column = FITTED ETAS):")
        print(table.round(4).to_string())

    plot_bss(results, FIGURES_DIR / "20_synthetic_vs_real.png", N_CATALOGS)
    plot_example(real, syns, FIGURES_DIR / "20_synthetic_catalog_example.png")
    plot_gk(gk, FIGURES_DIR / "20_gk_vs_true_mainshocks.png")
    print(f"\nTotal run time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
