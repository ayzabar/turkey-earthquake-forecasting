"""Step 18: Neural networks - hand-crafted features vs features learned from raw sequences.

Question (hypothesis H2, "complex ML does not beat simple models"): does a neural network
do better than logistic regression / LightGBM, and can it learn its own features from
the raw weekly history instead of the hand-crafted window summaries of 03_build_table?

Models (sklearn.neural_network.MLPClassifier; no class weights, so the outputs stay
probabilities):
  MLP features   evaluation.FEATURES with the log transform of models.py + standardisation
  MLP sequence   raw weekly sequences of the last N_LAGS = 52 full weeks before t:
                   n_cell_lag{k}   number of M >= Mc events in the cell in week t - k
                   n_nbr_lag{k}    number of M >= Mc events in the 8 neighbouring cells
                   mmax_cell_lag{k} largest magnitude in the cell in week t - k (0 if none)
                 (k = 1..52, week t - k = [t - 7k, t - 7k + 7) days), counts as log(1 + x),
                 plus log(clim_prob + 1e-4) (the long-term cell rate, same as in FEATURES)
                 = 157 inputs, standardised. No window sums, maxima or "days since".
  LR sequence    logistic regression on the same 157 inputs (separates the value of the
                 non-linearity from the value of the raw input representation)
Extra row (CSV only): MLP sequence without the clim_prob input (selected setting).

Hyperparameters are chosen on validation (fit 2005-2015, score 2016-2019) by Brier skill
score against climatology with the rule of 05_train_models.py: the grid goes from simple to
complex and a setting replaces the best only if it improves BSS by more than MIN_GAIN.
  MLP: hidden_layer_sizes x max_iter (epoch cap) x alpha (strong -> weak penalty),
       adam, learning_rate_init 1e-3, batch 200, early_stopping=False (its random inner
       split would mix weeks in time); training stops when the TRAINING loss stops
       improving (tol 1e-4, 10 epochs) or at max_iter. Convergence warnings are recorded.
  LR sequence: C in the grid of 05_train_models.py.
The selected setting is refit on train + valid (2005-2019) and evaluated ONCE on test
(2020-), as in 07_final_test.py. The mainshock target y_main (09_declustered.py) uses the
same selected setting, refit on y_main (no new search). Stability: the MLPs are refit with
5 seeds (config.SEED + 0..4); the main result is config.SEED.

Leakage checks: the sequences must cover only full weeks before t. Asserted by index
arithmetic, cross-checked against the table (lag 1 == n7, mmax7, nbr_n7), and tested by
injecting a synthetic event at exactly t (must not change the row at t) and at t - 1 s
(must change it).

Inputs:
  data/processed/table.parquet, data/processed/catalog_clean.parquet,
  data/processed/catalog_declustered.parquet, data/processed/pred_baselines.parquet (keys),
  results/test_results.csv, results/validation_results.csv, results/etas_results.csv,
  results/declustered_results.csv (reference numbers for the figures)
Outputs:
  data/processed/pred_neural.parquet   week, cell, period ('valid': fit on train, 'test':
                                       fit on train + valid), y, y_main, p_mlp_features,
                                       p_mlp_sequence, p_lr_sequence (+ __main versions)
  results/neural_grid.csv              every validation setting tried
  results/neural_results.csv           period x target x model x seed metrics
  results/figures/19_neural_comparison.png, 19_neural_validation_grid.png,
  results/figures/19_reliability_neural.png

Run from src/:  ../.venv/bin/python 18_neural.py
"""
import importlib.util
import itertools
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import (DOWNLOAD_END, FIGURES_DIR, HISTORY_START, PROCESSED_DIR, RESULTS_DIR,
                    SEED, TARGET_MAG)
from evaluation import (FEATURES, evaluate, fit_climatology, plot_reliability,
                        predict_climatology, time_split)
from models import _log_transform


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build_mod = _load("build_table", "03_build_table.py")
declustered_mod = _load("declustered", "09_declustered.py")

N_LAGS = 52
CHANNELS = ["n_cell", "n_nbr", "mmax_cell"]
SEQ_NAMES = [f"{c}_lag{k}" for c in CHANNELS for k in range(1, N_LAGS + 1)]
SEEDS = [SEED + k for k in range(5)]
HIDDEN = [(16,), (64,), (64, 32)]
EPOCHS = [10, 50, 200]                     # epoch cap (few epochs = early stop)
ALPHAS = [1.0, 1e-2, 1e-4]                 # strong -> weak penalty (simple -> complex)
LR_C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]   # same grid as 05_train_models
MIN_GAIN = 1e-4
KEYS = ["week", "cell", "period"]
MAIN_SUFFIX = "__main"
MODELS = {"mlp_features": "MLP features", "mlp_sequence": "MLP sequence",
          "lr_sequence": "LR sequence"}
TARGETS = {"raw": ("y", ""), "mainshock": ("y_main", MAIN_SUFFIX)}


# --------------------------------------------------------------------------- raw sequences
def weekly_bins(cat: pd.DataFrame):
    """Monday-aligned weekly count / neighbour count / max magnitude arrays of shape
    (n_lat, n_lon, n_bins); bin b covers days [d0 + 7b, d0 + 7b + 7) after HISTORY_START."""
    origin, end = pd.Timestamp(HISTORY_START), pd.Timestamp(DOWNLOAD_END)
    n_days = (end - origin).days
    df = build_mod.assign_cells(cat[(cat.time >= origin) & (cat.time < end)])
    count_mc, _, max_mag = build_mod.daily_arrays(df, origin, n_days)
    d0 = (7 - origin.weekday()) % 7          # first Monday on or after HISTORY_START
    n_bins = (n_days - d0) // 7
    n_lat, n_lon = count_mc.shape[:2]
    span = slice(d0, d0 + 7 * n_bins)
    cnt = count_mc[..., span].reshape(n_lat, n_lon, n_bins, 7).sum(-1)
    mx = max_mag[..., span].reshape(n_lat, n_lon, n_bins, 7).max(-1)
    return cnt, build_mod.neighbour_sum(cnt), mx, d0


def build_sequences(cat: pd.DataFrame, table: pd.DataFrame):
    """Raw (untransformed) sequences per table row: dict channel -> (n_rows, N_LAGS),
    column k-1 = week t - k."""
    cnt, nbr, mx, d0 = weekly_bins(cat)
    t = (table.week - pd.Timestamp(HISTORY_START)).dt.days.to_numpy()
    assert ((t - d0) % 7 == 0).all(), "table weeks are not aligned with the weekly bins"
    b = (t - d0) // 7                                     # bin that STARTS at t (target week)
    idx = b[:, None] - np.arange(1, N_LAGS + 1)[None, :]  # bins b-1, ..., b-52
    assert idx.min() >= 0, "not enough history for N_LAGS weeks"
    # Leakage guard: the newest input bin ends exactly at t, the oldest starts at t - 364 d.
    assert (d0 + 7 * (idx.max(axis=1) + 1) == t).all()
    assert (d0 + 7 * idx.min(axis=1) == t - 7 * N_LAGS).all()
    il, io = table.i_lat.to_numpy()[:, None], table.i_lon.to_numpy()[:, None]
    return {"n_cell": cnt[il, io, idx], "n_nbr": nbr[il, io, idx], "mmax_cell": mx[il, io, idx]}


def sequence_matrix(seq: dict, table: pd.DataFrame, with_clim: bool = True) -> np.ndarray:
    parts = [np.log1p(seq["n_cell"]), np.log1p(seq["n_nbr"]), seq["mmax_cell"]]
    if with_clim:
        parts.append(np.log(table.clim_prob.to_numpy() + 1e-4)[:, None])
    return np.hstack(parts).astype(np.float32)


def check_sequences(seq: dict, table: pd.DataFrame):
    """Cross-check lag 1 against the 7-day window features of 03_build_table."""
    assert np.array_equal(seq["n_cell"][:, 0], table.n7.to_numpy())
    assert np.array_equal(seq["n_nbr"][:, 0], table.nbr_n7.to_numpy())
    assert np.allclose(seq["mmax_cell"][:, 0], table.mmax7.to_numpy(), atol=1e-5)
    assert (seq["n_cell"].sum(axis=1) <= table.n365.to_numpy()).all()   # 364 d <= 365 d
    assert (seq["mmax_cell"].max(axis=1) <= table.mmax365.to_numpy() + 1e-5).all()
    print("Sequence check: lag 1 == n7 / nbr_n7 / mmax7 for all rows; 52-week sum <= n365")


def leakage_test(cat: pd.DataFrame, table: pd.DataFrame, seq: dict):
    """Injects a synthetic M6.0 event (a) at exactly t0 00:00 and (b) at t0 - 1 s in a cell
    and checks which rows' inputs change."""
    weeks = np.sort(table.week.unique())
    t0 = pd.Timestamp(weeks[len(weeks) // 2])
    cell = int(table.cell.value_counts().index[0])
    row = table[table.cell == cell].iloc[0]
    n_lon = build_mod.grid_shape()[1]
    nb_cell = cell + 1 if (cell + 1) in set(table.cell) and (cell + 1) % n_lon else None
    lat, lon = row.lat_center, row.lon_center

    def rows_at(c, wk):
        return np.flatnonzero(((table.cell == c) & (table.week == wk)).to_numpy())[0]

    def with_event(ts):
        fake = cat.iloc[[0]].copy()
        fake["time"], fake["lat"], fake["lon"], fake["mag"] = ts, lat, lon, 6.0
        fake["event_id"] = "synthetic"
        return build_sequences(pd.concat([cat, fake], ignore_index=True), table)

    week = pd.Timedelta(days=7)
    out = {}
    s = with_event(t0)                                            # (a) event AT t0
    r0, r1 = rows_at(cell, t0), rows_at(cell, t0 + week)
    r52, r53 = rows_at(cell, t0 + 52 * week), rows_at(cell, t0 + 53 * week)
    unchanged_t0 = all(np.array_equal(s[c][r0], seq[c][r0]) for c in CHANNELS)
    assert unchanged_t0, "LEAK: an event at t changed the inputs of the row at t"
    assert s["n_cell"][r1, 0] == seq["n_cell"][r1, 0] + 1 and s["mmax_cell"][r1, 0] == 6.0
    assert s["n_cell"][r52, 51] == seq["n_cell"][r52, 51] + 1
    assert all(np.array_equal(s[c][r53], seq[c][r53]) for c in CHANNELS)
    out["event at t0: row t0 unchanged"] = unchanged_t0
    out["event at t0: row t0+1w lag1 count +1, mmax 6.0"] = True
    out["event at t0: row t0+52w lag52 +1, row t0+53w unchanged"] = True
    if nb_cell is not None:
        rn = rows_at(nb_cell, t0 + week)
        assert s["n_nbr"][rn, 0] == seq["n_nbr"][rn, 0] + 1
        assert np.array_equal(s["n_cell"][rn], seq["n_cell"][rn])
        out["event at t0: neighbour row t0+1w n_nbr lag1 +1"] = True
    s = with_event(t0 - pd.Timedelta(seconds=1))                  # (b) event 1 s before t0
    assert s["n_cell"][r0, 0] == seq["n_cell"][r0, 0] + 1 and s["mmax_cell"][r0, 0] == 6.0
    out["event at t0-1s: row t0 lag1 count +1"] = True
    print(f"Leakage test (cell {cell}, t0 = {t0.date()}):")
    for k, v in out.items():
        print(f"  {k}: {'OK' if v else 'FAIL'}")


# --------------------------------------------------------------------------- models
def mlp(hidden, alpha, max_iter, seed=SEED):
    return MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=max_iter,
                         learning_rate_init=1e-3, batch_size=200, early_stopping=False,
                         shuffle=True, random_state=seed)


def mlp_features(hidden, alpha, max_iter, seed=SEED):
    return make_pipeline(FunctionTransformer(_log_transform), StandardScaler(),
                         mlp(hidden, alpha, max_iter, seed))


def mlp_sequence(hidden, alpha, max_iter, seed=SEED):
    return make_pipeline(StandardScaler(), mlp(hidden, alpha, max_iter, seed))


def lr_sequence(C, seed=SEED):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0 / C, max_iter=2000))


BUILDERS = {"mlp_features": mlp_features, "mlp_sequence": mlp_sequence,
            "lr_sequence": lr_sequence}
GRIDS = {
    "mlp_features": [dict(hidden=h, max_iter=e, alpha=a)
                     for h, e, a in itertools.product(HIDDEN, EPOCHS, ALPHAS)],
    "mlp_sequence": [dict(hidden=h, max_iter=e, alpha=a)
                     for h, e, a in itertools.product(HIDDEN, EPOCHS, ALPHAS)],
    "lr_sequence": [dict(C=c) for c in LR_C_GRID],
}


def fit_predict(key, params, X_fit, y_fit, X_eval, seed=SEED, return_fit_pred=False):
    """Returns forecast, number of iterations, whether a ConvergenceWarning was raised
    (and the in-sample forecast on X_fit if return_fit_pred)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = BUILDERS[key](**params, seed=seed).fit(X_fit, y_fit)
    n_iter = int(np.max(np.atleast_1d(model[-1].n_iter_)))
    warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    out = (model.predict_proba(X_eval)[:, 1], n_iter, warned)
    if return_fit_pred:
        out += (model.predict_proba(X_fit)[:, 1],)
    return out


def params_str(params) -> str:
    return json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in params.items()})


# --------------------------------------------------------------------------- figures
def reference_scores() -> dict:
    """{(target, model): {bss, roc_auc, pr_auc}} for the earlier models on test."""
    out = {}
    tr = pd.read_csv(RESULTS_DIR / "test_results.csv", index_col="model")
    for m in ["Climatology", "Logistic regression", "Gradient boosting"]:
        out[("raw", m)] = tr.loc[m, ["bss", "roc_auc", "pr_auc"]].to_dict()
    dec = pd.read_csv(RESULTS_DIR / "declustered_results.csv")
    dec = dec[(dec.period == "test") & (dec.scenario == "declustered")].set_index("model")
    for m in ["Climatology", "Logistic regression", "Gradient boosting"]:
        out[("mainshock", m)] = dec.loc[m, ["bss", "roc_auc", "pr_auc"]].to_dict()
    etas = pd.read_csv(RESULTS_DIR / "etas_results.csv")
    etas = etas[(etas.period == "test") & (etas.model == "ETAS")].set_index("target")
    for t in ["raw", "mainshock"]:
        out[(t, "ETAS")] = etas.loc[t, ["bss", "roc_auc", "pr_auc"]].to_dict()
    return out


def plot_comparison(results: pd.DataFrame, path, years: str):
    ref = reference_scores()
    test = results[results.period == "test"]
    names = ["Climatology", "Logistic regression", "Gradient boosting", "ETAS",
             "MLP features", "MLP sequence", "LR sequence"]
    labels = ["Clim.", "LR", "GB", "ETAS", "MLP\nfeat.", "MLP\nseq.", "LR\nseq."]
    colors = ["#9E9E9E", "#4C72B0", "#DD8452", "#55A868", "#8172B3", "#C44E52", "#937860"]
    metrics = [("bss", "Brier skill score"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for r, (target, tlabel) in enumerate([("raw", "Raw target (all M≥4)"),
                                          ("mainshock", "Mainshock target (declustered M≥4)")]):
        for c, (metric, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            vals, lo, hi = [], [], []
            for n in names:
                if (target, n) in ref:
                    vals.append(ref[(target, n)][metric]); lo.append(0); hi.append(0)
                    continue
                d = test[(test.target == target) & (test.model == n)]
                main = d[d.seed.isna() | (d.seed == SEED)][metric].iloc[0]
                vals.append(main)
                lo.append(main - d[metric].min()); hi.append(d[metric].max() - main)
            x = np.arange(len(names))
            bars = ax.bar(x, vals, color=colors, yerr=[lo, hi], capsize=4,
                          error_kw={"lw": 1})
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
            ax.set_xticks(x, labels, fontsize=8)
            ax.set_title(f"{mlabel} - {tlabel}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            if metric == "bss":
                ax.axhline(0, color="k", lw=0.8)
                if target == "mainshock":         # ETAS is far below; clip and label it
                    floor = -0.02
                    ax.set_ylim(floor, 0.01)
                    for xi, v in zip(x, vals):
                        if v < floor:
                            ax.annotate(f"{v:.3f} (clipped)", (xi, floor), xytext=(0, 4),
                                        textcoords="offset points", ha="center",
                                        fontsize=7, rotation=90, va="bottom", color="w")
            elif metric == "roc_auc":
                ax.set_ylim(0.5, max(vals) + 0.08)
            else:
                ax.set_ylim(0, max(vals) * 1.25)
    fig.suptitle(f"Test period{years}: neural networks vs earlier models "
                 f"(error bars: min-max over {len(SEEDS)} seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grid(grid: pd.DataFrame, path, linthresh: float = 0.05):
    """Validation BSS of every MLP setting. Symmetric-log y axis: linear in
    [-linthresh, linthresh], logarithmic beyond (the weakly regularised sequence networks
    reach BSS -0.5)."""
    val = pd.read_csv(RESULTS_DIR / "validation_results.csv", index_col="model")
    lr_seq = grid[grid.model == "LR sequence"].bss.max()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    styles = {10: ":", 50: "-", 200: "--"}
    markers = {10: "^", 50: "o", 200: "s"}
    colors = {1.0: "#4C72B0", 1e-2: "#DD8452", 1e-4: "#C44E52"}
    xlabels = [str(h) for h in HIDDEN]

    def xpos(hidden, e):
        return xlabels.index(hidden) + (EPOCHS.index(e) - 1) * 0.16

    for ax, model in zip(axes, ["MLP features", "MLP sequence"]):
        g = grid[grid.model == model]
        for (e, a), d in g.groupby(["max_iter", "alpha"]):
            d = d.set_index("hidden").loc[xlabels]
            x = np.array([xpos(h, e) for h in xlabels])
            y = d.bss.to_numpy()
            ax.plot(x, y, marker=markers[e], color=colors[a], ls=styles[e],
                    lw=1.2, ms=5, label=f"alpha={a:g}, max_iter={int(e)}")
        sel = g[g.selected].iloc[0]
        ax.scatter(xpos(sel.hidden, sel.max_iter), sel.bss, s=220, facecolors="none",
                   edgecolors="k", lw=1.5, zorder=5, label="selected")
        ax.axhline(val.loc["Logistic regression", "bss"], color="k", lw=1, ls=":",
                   label="LR (features)")
        ax.axhline(val.loc["Gradient boosting", "bss"], color="grey", lw=1, ls="-.",
                   label="GB (features)")
        ax.axhline(lr_seq, color="#937860", lw=1, ls=(0, (5, 2)), label="LR sequence (best C)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(HIDDEN)), [f"hidden={x}" for x in xlabels])
        ax.set_xlabel("Network size (simple → complex); within a size: max_iter 10 / 50 / 200")
        ax.set_title(model)
        ax.set_yscale("symlog", linthresh=linthresh, linscale=2)
        ax.set_ylim(-0.6, 0.045)
        ax.set_yticks([-0.5, -0.2, -0.1, -0.05, -0.025, 0, 0.01, 0.02, 0.03, 0.04])
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation BSS (2016–2019)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, loc="lower center", ncol=5)
    fig.suptitle("Validation grid: Brier skill score vs model complexity "
                 f"(symlog axis, linear within ±{linthresh})", fontsize=12)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    cat = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    dcat = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    target_events = dcat[dcat.mag >= TARGET_MAG - declustered_mod.EPS]
    assert np.array_equal(declustered_mod.weekly_target(target_events, table), table.y.to_numpy())
    mains = target_events[target_events.is_mainshock.astype(bool)]
    table["y_main"] = declustered_mod.weekly_target(mains, table)

    seq = build_sequences(cat, table)
    check_sequences(seq, table)
    leakage_test(cat, table, seq)
    X_seq = sequence_matrix(seq, table)
    X_seq_noclim = sequence_matrix(seq, table, with_clim=False)
    assert X_seq.shape[1] == len(SEQ_NAMES) + 1
    print(f"Sequence inputs: {X_seq.shape[1]} ({len(SEQ_NAMES)} raw + clim_prob)")

    train, valid, test = time_split(table)
    fit_rows = pd.concat([train, valid])
    pos = {n: table.index.get_indexer(d.index) for n, d in
           [("train", train), ("valid", valid), ("test", test), ("fit", fit_rows)]}

    def X(key, part, noclim=False):
        if key == "mlp_features":
            return table.iloc[pos[part]][FEATURES]
        return (X_seq_noclim if noclim else X_seq)[pos[part]]

    clim = {}
    for target, (col, _) in TARGETS.items():
        clim[("valid", target)] = predict_climatology(
            fit_climatology(train.assign(y=train[col])), valid)
        clim[("test", target)] = predict_climatology(
            fit_climatology(fit_rows.assign(y=fit_rows[col])), test)
    ref = pd.read_csv(RESULTS_DIR / "test_results.csv", index_col="model")
    assert abs(evaluate(test.y, clim[("test", "raw")], clim[("test", "raw")])["brier"]
               - ref.loc["Climatology", "brier"]) < 1e-12

    # ---- 1. validation grid (raw target); train BSS is in-sample (vs in-sample climatology)
    clim_train_insample = predict_climatology(fit_climatology(train), train)
    grid_rows, selected, valid_pred = [], {}, {}
    for key, name in MODELS.items():
        best = None
        for params in GRIDS[key]:
            t0 = time.time()
            p, n_iter, warned, p_tr = fit_predict(key, params, X(key, "train"), train.y,
                                                  X(key, "valid"), return_fit_pred=True)
            s = evaluate(valid.y, p, clim[("valid", "raw")])
            s_tr = evaluate(train.y, p_tr, clim_train_insample)
            row = {"model": name, "params": params_str(params),
                   "hidden": str(params.get("hidden", "")), "alpha": params.get("alpha"),
                   "max_iter": params.get("max_iter"), "C": params.get("C"), **s,
                   "train_bss": s_tr["bss"], "train_roc_auc": s_tr["roc_auc"],
                   "n_iter": n_iter, "convergence_warning": warned,
                   "seconds": round(time.time() - t0, 1)}
            grid_rows.append(row)
            if best is None or s["bss"] > best[1]["bss"] + MIN_GAIN:
                best = (params, s, p, len(grid_rows) - 1)
            print(f"{name:13s} {params_str(params):48s} train BSS={s_tr['bss']:.4f} "
                  f"valid BSS={s['bss']:.4f} "
                  f"ROC={s['roc_auc']:.3f} PR={s['pr_auc']:.3f} iter={n_iter}"
                  f"{' (not converged)' if warned else ''} {row['seconds']}s", flush=True)
        selected[key] = best[0]
        valid_pred[(key, "raw")] = best[2]
        grid_rows[best[3]]["selected"] = True
    grid = pd.DataFrame(grid_rows)
    grid["selected"] = grid["selected"].fillna(False).astype(bool)
    grid.to_csv(RESULTS_DIR / "neural_grid.csv", index=False)
    print("Selected:", {MODELS[k]: params_str(v) for k, v in selected.items()})
    print(f"[{time.time() - t_start:.0f}s] grid done", flush=True)

    # ---- 2. final fits: valid (fit on train) and test (fit on train + valid), both targets,
    #         MLPs with every seed; LR sequence is deterministic (one fit)
    res_rows, test_pred = [], {}

    def record(period, target, name, seed, p, n_iter=None, warned=None, note=""):
        col = TARGETS[target][0]
        d = valid if period == "valid" else test
        s = evaluate(d[col], p, clim[(period, target)])
        res_rows.append({"period": period, "target": target, "model": name, "seed": seed,
                         **s, "n_iter": n_iter, "convergence_warning": warned, "note": note})

    for target, (col, _) in TARGETS.items():
        for period in ["valid", "test"]:
            record(period, target, "Climatology", None, clim[(period, target)])
    for key, name in MODELS.items():
        params = selected[key]
        seeds = SEEDS if key.startswith("mlp") else [SEED]
        for target, (col, _) in TARGETS.items():
            for period, fit_part, ev_part in [("valid", "train", "valid"),
                                              ("test", "fit", "test")]:
                y_fit = table[col].to_numpy()[pos[fit_part]]
                for seed in seeds:
                    if period == "valid" and target == "raw" and seed == SEED:
                        p, n_iter, warned = valid_pred[(key, "raw")], None, None
                    else:
                        p, n_iter, warned = fit_predict(key, params, X(key, fit_part), y_fit,
                                                        X(key, ev_part), seed)
                    record(period, target, name, seed if key.startswith("mlp") else None,
                           p, n_iter, warned)
                    if seed == SEED:
                        (valid_pred if period == "valid" else test_pred)[(key, target)] = p
        print(f"[{time.time() - t_start:.0f}s] {name} final fits done", flush=True)
    # Extra: MLP sequence without the clim_prob input (raw target, SEED)
    params = selected["mlp_sequence"]
    for period, fit_part, ev_part in [("valid", "train", "valid"), ("test", "fit", "test")]:
        y_fit = table.y.to_numpy()[pos[fit_part]]
        p, n_iter, warned = fit_predict("mlp_sequence", params, X("mlp_sequence", fit_part, True),
                                        y_fit, X("mlp_sequence", ev_part, True))
        record(period, "raw", "MLP sequence (no clim_prob)", SEED, p, n_iter, warned,
               note="156 raw inputs only")
    results = pd.DataFrame(res_rows)
    results.to_csv(RESULTS_DIR / "neural_results.csv", index=False)

    # ---- 3. summary
    main_rows = results[(results.seed.isna()) | (results.seed == SEED)]
    print("\nMain results (seed = config.SEED):")
    print(main_rows[["period", "target", "model", "bss", "roc_auc", "pr_auc",
                     "mean_forecast", "event_rate"]].round(4).to_string(index=False))
    spread = (results[results.model.isin(["MLP features", "MLP sequence"])]
              .groupby(["period", "target", "model"]).bss.agg(["mean", "std", "min", "max",
                                                               "count"]))
    print(f"\nSeed spread of BSS ({len(SEEDS)} seeds):\n" + spread.round(4).to_string())

    # ---- 4. prediction file, same keys and order as pred_baselines.parquet
    parts = []
    for period, d in [("valid", valid), ("test", test)]:
        out = d[["week", "cell"]].assign(period=period, y=d.y.to_numpy(),
                                         y_main=d.y_main.to_numpy())
        for key in MODELS:
            for target, (_, suffix) in TARGETS.items():
                src = valid_pred if period == "valid" else test_pred
                out[f"p_{key}{suffix}"] = src[(key, target)]
        parts.append(out)
    pred = pd.concat(parts, ignore_index=True)
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    assert len(pred) == len(base)
    for k in KEYS + ["y", "y_main"]:
        assert np.array_equal(pred[k].to_numpy(), base[k].to_numpy()), f"key {k} differs"
    pred.to_parquet(PROCESSED_DIR / "pred_neural.parquet", index=False)
    print(f"\nWrote pred_neural.parquet: {len(pred):,} rows, keys identical to "
          f"pred_baselines.parquet (same order)")

    # ---- 5. figures
    years = f" ({test.week.dt.year.min()}–{test.week.dt.year.max()})"
    plot_comparison(results, FIGURES_DIR / "19_neural_comparison.png", years)
    plot_grid(grid, FIGURES_DIR / "19_neural_validation_grid.png")
    b_test = base[base.period == "test"]
    plot_reliability({"Climatology": clim[("test", "raw")],
                      "Logistic regression": b_test.p_logistic_regression.to_numpy(),
                      "MLP features": test_pred[("mlp_features", "raw")],
                      "MLP sequence": test_pred[("mlp_sequence", "raw")],
                      "LR sequence": test_pred[("lr_sequence", "raw")]},
                     test.y, FIGURES_DIR / "19_reliability_neural.png",
                     f"Reliability on test{years}, neural networks")
    print(f"Total time {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
