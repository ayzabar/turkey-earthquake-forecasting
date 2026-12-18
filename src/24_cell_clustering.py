"""Step 24: Unsupervised learning - k-means clustering of cells into seismic regimes.

In two sentences: we grouped the cells by their seismic behaviour with k-means; then we
tested whether a separate model per group forecasts better than one model for all of
Turkey.

1. Cell profiles from the TRAINING period only (the weeks of time_split's train set,
   2005-01-03 .. 2015-12-28), so nothing from validation or test leaks into the groups.
   Five interpretable variables per cell (see PROFILE_VARS), standardised.
   Gardner-Knopoff is re-run here on events BEFORE the end of training only (the stored
   catalog_declustered.parquet was declustered on the whole catalog, and its foreshock
   windows look forward in time).
2. k-means (random_state = config.SEED, n_init = N_INIT) for K = 2..8; K is chosen by
   the silhouette score: the K with the highest mean silhouette (a practical tie, within
   SIL_TOL, goes to the smaller K). The elbow (inertia) curve is shown for reference.
   Clusters are relabelled 0..K-1 by increasing activity (deep clusters last) and named
   by a simple rule from their centres (cluster_names).
3. Does clustering help forecasting? On VALIDATION (fit on train), same frozen C:
     global LR        the existing model (models.logistic_regression on FEATURES)
     cluster LR       one LR per cluster, each fitted on the rows of its own cells only
     cluster one-hot  global LR on FEATURES + one-hot cluster indicators
   for every K in 2..8 (sensitivity), the chosen K being the main one. The variant is
   selected on validation at the chosen K (rule of 05: a cluster variant must beat the
   global LR by more than MIN_GAIN in BSS). Then the TEST period is evaluated ONCE with
   all models refit on train + validation (as in 07_final_test.py, same cluster labels),
   with a 4-week block bootstrap 95% interval for the BSS difference to the global LR.
4. Within-cluster BSS of the existing global LR test forecasts
   (data/processed/test_predictions.parquet): where does the skill live?

Inputs:
  data/processed/table.parquet, data/processed/catalog_clean.parquet,
  data/processed/test_predictions.parquet, results/selected_params.json
Outputs:
  results/clustering_profiles.csv      per cell: location, profile variables, cluster
  results/clustering_k_selection.csv   K, silhouette, inertia, cluster sizes
  results/clustering_results.csv       validation / test BSS of the variants, bootstrap
                                       intervals, within-cluster BSS
  data/processed/pred_clustering.parquet  week, cell, period ('valid'/'test'), y,
                                       p_cluster_lr, p_cluster_onehot_lr (chosen K)
  results/figures/25_cluster_map.png, 25_cluster_profiles.png, 25_k_selection.png,
  results/figures/25_clustering_bss.png

Run from src/:  ../.venv/bin/python 24_cell_clustering.py
"""
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import (CELL_DEG, FEATURE_MC, FIGURES_DIR, HORIZON_DAYS, PROCESSED_DIR, REGION,
                    RESULTS_DIR, SEED, TARGET_MAG)
from declustering import gardner_knopoff
from evaluation import FEATURES, evaluate, fit_climatology, predict_climatology, time_split
from metrics_extra import block_bootstrap, summarise_bootstrap
from models import logistic_regression

_spec = importlib.util.spec_from_file_location("build_table",
                                               Path(__file__).with_name("03_build_table.py"))
build_table_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_table_mod)

EPS = 1e-9
K_RANGE = range(2, 9)
N_INIT = 50
SIL_TOL = 0.005         # silhouettes equal to the 2nd decimal count as a tie -> smaller K
MIN_GAIN = 1e-4         # same selection rule as 05_train_models.py
MIN_POSITIVES = 50      # warn if a cluster has fewer positive training rows than this
AFTERSHOCK_PRIOR = 5    # pseudo-events shrinking the aftershock fraction of sparse cells
BLOCK_WEEKS, N_BOOT = 4, 1000

# Profile variables (one line of justification each):
PROFILE_VARS = {
    # how active the cell is: log10 yearly number of M >= Mc events (complete catalog part)
    "log_rate_mc": "log10 rate M>=Mc [1/yr]",
    # how clustered in time: log10 index of dispersion (variance / mean) of weekly M >= Mc
    # counts; 0 for a Poisson process whatever the rate, > 0 for bursts (unlike the
    # coefficient of variation, it does not grow just because a cell is quiet)
    "log_dispersion": "log10 dispersion (var/mean)",
    # how much of the activity is triggered: share of M >= Mc events that Gardner-Knopoff
    # assigns to another event's cluster (aftershocks / foreshocks)
    "aftershock_frac": "aftershock fraction (GK)",
    # how large the earthquakes get: largest magnitude in the training period
    "mmax": "max magnitude",
    # tectonic setting: median hypocentre depth (median, because many events carry fixed
    # default depths such as 2, 5 or 10 km); deep cells are the subduction arcs
    "depth_median": "median depth [km]",
}
VARIANTS = {"global": "Global LR", "cluster": "Cluster LR", "onehot": "Cluster one-hot LR"}
PRED_COLS = {"cluster": "p_cluster_lr", "onehot": "p_cluster_onehot_lr"}


# --------------------------------------------------------------------------- 1. profiles
def training_window(train: pd.DataFrame):
    start = train.week.min()
    end = train.week.max() + pd.Timedelta(days=HORIZON_DAYS)
    return start, end, train.week.nunique()


def cell_profiles(catalog: pd.DataFrame, cells: np.ndarray, start, end, n_weeks) -> pd.DataFrame:
    """Profile variables of every cell from the events in [start, end) only."""
    mc = catalog[(catalog.mag >= FEATURE_MC - EPS) & (catalog.time < end)].copy()
    # Gardner-Knopoff on events before the end of training only (earlier years included
    # so that sequences which started before 2005, e.g. 1999 Izmit, are recognised).
    mc["aftershock"] = ~gardner_knopoff(mc).is_mainshock.to_numpy()
    ev = build_table_mod.assign_cells(mc[mc.time >= start])
    n_lon = build_table_mod.grid_shape()[1]
    ev["cell"] = ev.i_lat * n_lon + ev.i_lon
    ev["wk"] = ((ev.time - start) // pd.Timedelta(days=7)).astype(int)
    years = n_weeks * 7 / 365.25

    g = ev.groupby("cell")
    n = g.size().reindex(cells, fill_value=0)
    prof = pd.DataFrame(index=pd.Index(cells, name="cell"))
    prof["n_events_mc"] = n
    prof["n_events_m4"] = ev[ev.mag >= TARGET_MAG - EPS].groupby("cell").size() \
        .reindex(cells, fill_value=0)
    prof["log_rate_mc"] = np.log10((n + 0.5) / years)          # +0.5: no log(0)
    weekly = ev.groupby(["cell", "wk"]).size().unstack(fill_value=0) \
        .reindex(index=cells, columns=range(n_weeks), fill_value=0)
    mean, var = weekly.mean(axis=1), weekly.var(axis=1)
    disp = np.where(mean > 0, var / mean.where(mean > 0, 1.0), 1.0)
    prof["log_dispersion"] = np.log10(np.clip(disp, 1.0, None))  # < 1 (under-dispersed) -> 0
    overall = ev.aftershock.mean()
    n_after = g.aftershock.sum().reindex(cells, fill_value=0)
    prof["aftershock_frac"] = (n_after + AFTERSHOCK_PRIOR * overall) / (n + AFTERSHOCK_PRIOR)
    prof["mmax"] = g.mag.max().reindex(cells).fillna(FEATURE_MC)
    prof["depth_median"] = g.depth.median().reindex(cells).fillna(ev.depth.median())
    return prof


# --------------------------------------------------------------------------- 2. k-means
def run_kmeans(X: np.ndarray, k: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X)


def activity_score(z: pd.DataFrame) -> pd.Series:
    """Mean standardised value of the four activity variables (all except depth)."""
    return z[["log_rate_mc", "log_dispersion", "aftershock_frac", "mmax"]].mean(axis=1)


def is_deep(z_centres: pd.DataFrame) -> pd.Series:
    return z_centres.depth_median > 1.0


def ordered_labels(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Relabels clusters 0..K-1 by increasing activity, deep clusters last, so that the
    numbering is stable and readable."""
    z = pd.DataFrame(X, columns=list(PROFILE_VARS)).groupby(labels).mean()
    key = activity_score(z) + 100 * is_deep(z)
    rank = {old: new for new, old in enumerate(key.sort_values().index)}
    return np.array([rank[l] for l in labels])


def cluster_names(X: np.ndarray, labels: np.ndarray) -> dict:
    """Plain names from the cluster centres (standardised units): depth > 1 SD above the
    mean -> deep arc; the other clusters by activity rank (lowest = quiet, highest =
    active / bursty, any in between = moderate)."""
    z = pd.DataFrame(X, columns=list(PROFILE_VARS)).groupby(labels).mean()
    deep = is_deep(z)
    shallow = activity_score(z[~deep]).sort_values().index.tolist()
    names = {c: "deep (subduction arc)" for c in z.index[deep]}
    for i, c in enumerate(shallow):
        if i == len(shallow) - 1 and len(shallow) > 1:
            names[c] = "active, bursty (aftershock-dominated)"
        elif i == 0:
            names[c] = "quiet background"
        else:
            names[c] = f"moderate background {i}" if len(shallow) > 3 else "moderate background"
    return names


def k_selection(X: np.ndarray):
    rows, fits = [], {}
    for k in K_RANGE:
        km = run_kmeans(X, k)
        lab = ordered_labels(X, km.labels_)
        fits[k] = lab
        rows.append({"k": k, "silhouette": silhouette_score(X, km.labels_),
                     "inertia": km.inertia_,
                     "cluster_sizes": "/".join(map(str, np.bincount(lab)))})
    sel = pd.DataFrame(rows)
    best = sel.silhouette.max()
    k_star = int(sel[sel.silhouette >= best - SIL_TOL].k.min())
    sel["chosen"] = sel.k == k_star
    return sel, fits, k_star


# --------------------------------------------------------------------------- 3. forecasting
def onehot(rows: pd.DataFrame, cell_cluster: pd.Series, k: int) -> pd.DataFrame:
    lab = rows.cell.map(cell_cluster).to_numpy()
    X = rows[FEATURES].copy()
    for c in range(k):
        X[f"cluster_{c}"] = (lab == c).astype(float)
    return X


def fit_predict(fit_rows, eval_rows, cell_cluster: pd.Series, k: int, C: float, log=None):
    """Forecasts of the three variants for eval_rows, models fitted on fit_rows."""
    out = {}
    model = logistic_regression(C).fit(fit_rows[FEATURES], fit_rows.y)
    out["global"] = model.predict_proba(eval_rows[FEATURES])[:, 1]

    p = np.full(len(eval_rows), np.nan)
    lab_fit = fit_rows.cell.map(cell_cluster).to_numpy()
    lab_eval = eval_rows.cell.map(cell_cluster).to_numpy()
    for c in range(k):
        f = fit_rows[lab_fit == c]
        n_pos = int(f.y.sum())
        if log is not None:
            log.append({"k": k, "cluster": c, "fit_rows": len(f), "fit_positives": n_pos})
        if n_pos < MIN_POSITIVES:
            warnings.warn(f"K={k}, cluster {c}: only {n_pos} positive rows to fit on")
        m = logistic_regression(C).fit(f[FEATURES], f.y)
        mask = lab_eval == c
        if mask.any():
            p[mask] = m.predict_proba(eval_rows.loc[mask, FEATURES])[:, 1]
    out["cluster"] = p

    Xf, Xe = onehot(fit_rows, cell_cluster, k), onehot(eval_rows, cell_cluster, k)
    m = logistic_regression(C).fit(Xf, fit_rows.y)
    out["onehot"] = m.predict_proba(Xe)[:, 1]
    return out


def within_cluster_bss(df: pd.DataFrame, p_col: str, ref_col: str, names: dict,
                       label: str) -> list:
    """BSS of one forecast inside every cluster (reference: climatology on the same rows),
    a block-bootstrap 95% interval, and the cluster's share of the total Brier gain."""
    se = (df[p_col] - df.y) ** 2
    se_ref = (df[ref_col] - df.y) ** 2
    total_gain = se_ref.sum() - se.sum()
    rows = []
    for c in sorted(df.cluster.unique()):
        d = df[df.cluster == c]
        point = evaluate(d.y, d[p_col], d[ref_col])
        boot = block_bootstrap(d.y, {"ref": d[ref_col], "m": d[p_col]}, "ref", d.week,
                               BLOCK_WEEKS, N_BOOT, SEED)
        b = boot[boot.model == "m"].bss
        gain = se_ref[d.index].sum() - se[d.index].sum()
        rows.append({"section": "within_cluster", "period": "test", "forecast": label,
                     "subset": f"cluster {c}: {names[c]}", "cluster": c,
                     "n_cells": d.cell.nunique(), "n_rows": len(d),
                     "n_events": int(d.y.sum()), **point,
                     "bss_ci_low": b.quantile(0.025), "bss_ci_high": b.quantile(0.975),
                     "share_of_brier_gain": gain / total_gain})
    return rows


# --------------------------------------------------------------------------- 4. figures
CLUSTER_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860",
                  "#DA8BC3", "#8C8C8C"]


def plot_k_selection(sel: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(sel.k, sel.silhouette, "o-", color="#4C72B0")
    axes[1].plot(sel.k, sel.inertia, "o-", color="#555555")
    k_star = int(sel[sel.chosen].k.iloc[0])
    for ax, col in zip(axes, ["silhouette", "inertia"]):
        ax.axvline(k_star, color="#C44E52", ls="--", lw=1, label=f"chosen K = {k_star}")
        ax.set_xlabel("Number of clusters K")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Mean silhouette (higher = better separated)")
    axes[1].set_ylabel("Inertia (within-cluster sum of squares)")
    axes[0].set_title("Silhouette score")
    axes[1].set_title("Elbow curve")
    fig.suptitle("Choice of K for k-means on standardised cell profiles (2005-2015)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cluster_map(prof: pd.DataFrame, names: dict, events: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.scatter(events.lon, events.lat, s=1, color="#bbbbbb", zorder=1,
               label=f"M >= {TARGET_MAG:g} events 2005-2015")
    h = CELL_DEG / 2
    for c in sorted(names):
        d = prof[prof.cluster == c]
        for _, r in d.iterrows():
            ax.add_patch(plt.Rectangle((r.lon_center - h, r.lat_center - h), CELL_DEG,
                                       CELL_DEG, facecolor=CLUSTER_COLORS[c], alpha=0.75,
                                       edgecolor="white", lw=0.8, zorder=2))
        ax.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor=CLUSTER_COLORS[c],
                                   label=f"{c}: {names[c]} ({len(d)} cells)"))
    ax.set_xlim(REGION["lon_min"], REGION["lon_max"])
    ax.set_ylim(REGION["lat_min"], REGION["lat_max"])
    ax.set_aspect(1 / np.cos(np.deg2rad(39)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Seismic regimes of the cells (k-means on 2005-2015 profiles)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9,
              frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cluster_profiles(prof: pd.DataFrame, names: dict, path):
    vars_ = list(PROFILE_VARS)
    fig, axes = plt.subplots(1, len(vars_), figsize=(3.2 * len(vars_), 4.2))
    ks = sorted(names)
    for ax, v in zip(axes, vars_):
        data = [prof.loc[prof.cluster == c, v].to_numpy() for c in ks]
        bp = ax.boxplot(data, positions=ks, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 3})
        for patch, c in zip(bp["boxes"], ks):
            patch.set_facecolor(CLUSTER_COLORS[c])
            patch.set_alpha(0.6)
        ax.plot(ks, [d.mean() for d in data], "kD", ms=6, label="cluster centre (mean)")
        ax.set_title(PROFILE_VARS[v], fontsize=10)
        ax.set_xticks(ks)
        ax.set_xlabel("Cluster")
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8, loc="upper left")
    labels = ", ".join(f"{c} = {names[c]}" for c in ks)
    fig.suptitle(f"Cluster profiles in original units ({labels})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bss(valid: pd.DataFrame, test_ci: pd.DataFrame, k_star: int, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for i, (key, name) in enumerate(VARIANTS.items()):
        d = valid[valid.variant == name].sort_values("k")
        ax.plot(d.k, d.bss, "o-", color=CLUSTER_COLORS[i], label=name)
    ax.axvline(k_star, color="#C44E52", ls="--", lw=1, label=f"chosen K = {k_star}")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Brier skill score vs climatology")
    ax.set_title("Validation 2016-2019 (fit on 2005-2015)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    names = list(VARIANTS.values())
    for i, name in enumerate(names):
        r = test_ci[test_ci.name == name].iloc[0]
        ax.errorbar(i, r.estimate, yerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]],
                    fmt="o", color=CLUSTER_COLORS[i], capsize=5, ms=8)
        ax.text(i + 0.08, r.estimate, f"{r.estimate:.3f}", va="center", fontsize=9)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_xlim(-0.5, len(names) - 0.3)
    ax.set_ylabel("Brier skill score vs climatology")
    ax.set_title(f"Test 2020- (refit 2005-2019), K = {k_star}\nblock-bootstrap 95% CI")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    catalog = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    train, valid, test = time_split(table)
    with open(RESULTS_DIR / "selected_params.json") as f:
        C = json.load(f)["Logistic regression"]["C"]

    # 1. profiles (training period only)
    start, end, n_weeks = training_window(train)
    cells = np.sort(table.cell.unique())
    prof = cell_profiles(catalog, cells, start, end, n_weeks)
    loc = table.drop_duplicates("cell").set_index("cell")[["lat_center", "lon_center"]]
    prof = loc.loc[cells].join(prof)
    print(f"Profiles of {len(prof)} cells from {start.date()} to {end.date()} "
          f"({n_weeks} weeks); cells without M >= Mc events: {(prof.n_events_mc == 0).sum()}")
    print("Correlation of the profile variables:\n"
          + prof[list(PROFILE_VARS)].corr().round(2).to_string())
    X = StandardScaler().fit_transform(prof[list(PROFILE_VARS)])

    # 2. k-means, choice of K
    sel, fits, k_star = k_selection(X)
    sel.to_csv(RESULTS_DIR / "clustering_k_selection.csv", index=False)
    print("\nK selection:\n" + sel.round(3).to_string(index=False))
    prof["cluster"] = fits[k_star]
    names = cluster_names(X, prof.cluster.to_numpy())
    prof["cluster_name"] = prof.cluster.map(names)
    prof.to_csv(RESULTS_DIR / "clustering_profiles.csv")
    centres = prof.groupby("cluster")[list(PROFILE_VARS)].mean()
    centres.insert(0, "n_cells", prof.groupby("cluster").size())
    centres.insert(0, "name", pd.Series(names))
    print(f"\nChosen K = {k_star}. Cluster centres (original units):\n"
          + centres.round(2).to_string())
    for c in sorted(names):
        d = prof[prof.cluster == c]
        print(f"  cluster {c} ({names[c]}): {len(d)} cells, mean position "
              f"({d.lat_center.mean():.1f}N, {d.lon_center.mean():.1f}E)")

    events = catalog[(catalog.time >= start) & (catalog.time < end)
                     & (catalog.mag >= TARGET_MAG - EPS)]
    plot_k_selection(sel, FIGURES_DIR / "25_k_selection.png")
    plot_cluster_map(prof, names, events, FIGURES_DIR / "25_cluster_map.png")
    plot_cluster_profiles(prof, names, FIGURES_DIR / "25_cluster_profiles.png")

    # 3a. validation: fit on train, every K (sensitivity), chosen K is the main one
    p_clim_v = predict_climatology(fit_climatology(train), valid)
    result_rows, fit_log = [], []
    valid_preds = {}
    for k in K_RANGE:
        cc = pd.Series(fits[k], index=cells)
        preds = fit_predict(train, valid, cc, k, C, log=fit_log)
        if k == k_star:
            valid_preds = preds
        for key, p in preds.items():
            result_rows.append({"section": "validation", "period": "valid", "k": k,
                                "chosen_k": k == k_star, "variant": VARIANTS[key],
                                "subset": "all cells", **evaluate(valid.y, p, p_clim_v)})
    val = pd.DataFrame(result_rows)
    fit_log = pd.DataFrame(fit_log)
    print("\nPositive training rows per cluster (chosen K):\n"
          + fit_log[fit_log.k == k_star].to_string(index=False))
    print("\nValidation BSS (fit on train):\n"
          + val.pivot(index="k", columns="variant", values="bss").round(4).to_string())

    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    b = base[base.period == "valid"].set_index(["week", "cell"]).p_logistic_regression
    diff = np.abs(b.loc[list(zip(valid.week, valid.cell))].to_numpy() - valid_preds["global"])
    print(f"Check: global LR on validation vs pred_baselines.parquet, max abs diff {diff.max():.1e}")

    v = val[val.chosen_k].set_index("variant").bss
    selected = "Global LR"
    for name in ["Cluster LR", "Cluster one-hot LR"]:
        if v[name] > v[selected] + MIN_GAIN:
            selected = name
    print(f"Selected on validation (K = {k_star}): {selected}")

    # 3b. test, ONCE: refit on train + validation (as in 07), same cluster labels
    fit_rows = pd.concat([train, valid])
    cc = pd.Series(fits[k_star], index=cells)
    p_clim_t = predict_climatology(fit_climatology(fit_rows), test)
    test_preds = fit_predict(fit_rows, test, cc, k_star, C, log=None)
    tp = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    diff = np.abs(tp.p_logistic_regression.to_numpy() - test_preds["global"]).max()
    print(f"Check: global LR on test vs test_predictions.parquet, max abs diff {diff:.1e}")

    forecasts = {"Climatology": p_clim_t, **{VARIANTS[k]: p for k, p in test_preds.items()}}
    point = {m: evaluate(test.y, p, p_clim_t) for m, p in forecasts.items()}
    boot = block_bootstrap(test.y, forecasts, "Climatology", test.week, BLOCK_WEEKS, N_BOOT,
                           SEED)
    pairs = [(m, "Global LR") for m in ["Cluster LR", "Cluster one-hot LR"]]
    ci = summarise_bootstrap(boot, point, pairs, metrics=["bss"])
    for m in VARIANTS.values():
        r = ci[(ci.kind == "model") & (ci.name == m)].iloc[0]
        result_rows.append({"section": "test", "period": "test", "k": k_star, "chosen_k": True,
                            "variant": m, "subset": "all cells", "selected": m == selected,
                            **point[m], "bss_ci_low": r.ci_low, "bss_ci_high": r.ci_high})
    for a, b_ in pairs:
        r = ci[(ci.kind == "difference") & (ci.name == f"{a} - {b_}")].iloc[0]
        result_rows.append({"section": "test_difference", "period": "test", "k": k_star,
                            "chosen_k": True, "variant": f"{a} - {b_}", "subset": "all cells",
                            "selected": a == selected, "bss": r.estimate,
                            "bss_ci_low": r.ci_low, "bss_ci_high": r.ci_high,
                            "p_le0": r.p_le0})
    print(f"\nTEST (once), K = {k_star}, block bootstrap {BLOCK_WEEKS} weeks, {N_BOOT} reps:\n"
          + ci[["kind", "name", "estimate", "ci_low", "ci_high", "p_le0"]].round(4)
          .to_string(index=False))

    # 4. where does the skill live? within-cluster BSS of the existing global LR (07)
    tp["cluster"] = tp.cell.map(cc)
    wc = within_cluster_bss(tp.reset_index(drop=True), "p_logistic_regression",
                            "p_climatology", names, "Global LR (test_predictions)")
    tt = test[["week", "cell", "y"]].reset_index(drop=True).assign(
        cluster=lambda d: d.cell.map(cc), p_clim=p_clim_t,
        **{PRED_COLS[k]: test_preds[k] for k in PRED_COLS})
    for k, col in PRED_COLS.items():
        wc += within_cluster_bss(tt, col, "p_clim", names, VARIANTS[k])
    wc = pd.DataFrame(wc)
    print("\nWithin-cluster test BSS:\n" + wc[["forecast", "subset", "n_cells", "n_events",
                                               "bss", "bss_ci_low", "bss_ci_high",
                                               "share_of_brier_gain"]].round(3)
          .to_string(index=False))

    results = pd.concat([pd.DataFrame(result_rows), wc], ignore_index=True)
    results.to_csv(RESULTS_DIR / "clustering_results.csv", index=False)

    test_ci = ci[ci.kind == "model"]
    plot_bss(val, test_ci, k_star, FIGURES_DIR / "25_clustering_bss.png")

    # forecasts for later evaluation (only the new variants: the global LR is already in
    # pred_baselines.parquet as p_logistic_regression)
    parts = []
    for period, rows, preds in [("valid", valid, valid_preds), ("test", test, test_preds)]:
        d = rows[["week", "cell", "y"]].copy()
        d.insert(2, "period", period)
        for key, col in PRED_COLS.items():
            d[col] = preds[key]
        parts.append(d)
    pd.concat(parts, ignore_index=True).to_parquet(PROCESSED_DIR / "pred_clustering.parquet")
    print("\nWrote results/clustering_*.csv, data/processed/pred_clustering.parquet, "
          "results/figures/25_*.png")


if __name__ == "__main__":
    main()
