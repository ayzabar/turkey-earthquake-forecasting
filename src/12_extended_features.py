"""Step 12: Do literature "precursor" features (b-value, Benioff strain, quiescence, ...)
help, especially for MAINSHOCKS? Plus feature importance and an entropy decision tree.

Steps
  1. table_extended = table.parquet + EXTRA_FEATURES (src/features_extra.py, computed only
     from events before t) + y_main (M >= 4 MAINSHOCK in [t, t + 7 d), Gardner-Knopoff
     declustering from catalog_declustered.parquet, same as 09_declustered.py).
  2. For each target (y = all M >= 4, y_main = mainshocks only), feature set
     (base = evaluation.FEATURES, extended = base + EXTRA_FEATURES) and model
     (logistic regression, gradient boosting, entropy decision tree):
       - hyperparameters chosen ONLY on validation (2016-2019, fit on train) by BSS
         against the climatology of the same target; grids run simple -> complex and a
         setting must beat the current best by MIN_GAIN (ties -> simpler), as in
         05_train_models.py (same LR/GB grids);
       - refit on train + validation, evaluated ONCE on test (2020-).
     Check: base features + raw target must reproduce selected_params.json and
     validation_results.csv / test_results.csv.
  3. Feature importance of the validation-stage models (fit on train, scored on
     validation): GB gain, GB permutation importance (BSS drop, 5 repeats),
     LR standardized coefficients, tree entropy importance.
  4. Decision tree (criterion="entropy", the information-gain idea of ID3): rules of the
     selected tree and of a readable depth-3 tree, leaf calibration on test.

Inputs:  data/processed/{table, catalog_clean, catalog_declustered}.parquet,
         results/{selected_params.json, validation_results.csv, test_results.csv}
Outputs: data/processed/table_extended.parquet, data/processed/pred_extended.parquet,
         results/extended_features_results.csv, results/feature_importance.csv,
         results/decision_tree_rules.txt, results/figures/13_*.png
"""
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, SEED, TARGET_MAG
from evaluation import (FEATURES, brier_skill, evaluate, fit_climatology, plot_reliability,
                        predict_climatology, time_split)
from features_extra import EXTRA_FEATURES, add_extra_features
from models import _log_transform, gradient_boosting, logistic_regression


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train_mod = _load("train_models", "05_train_models.py")      # grids + selection rule
declustered_mod = _load("declustered", "09_declustered.py")  # weekly_target()

FEATURE_SETS = {"base": FEATURES, "extended": FEATURES + EXTRA_FEATURES}
TARGETS = {"y": "all M>=4 (raw)", "y_main": "M>=4 mainshocks (declustered)"}
TREE_GRID = {"max_depth": [2, 3, 4, 5, 6, 7, 8],
             "min_samples_leaf": [2000, 1000, 500, 200, 100]}   # large leaf = simpler
SKEWED_EXTRA = ["benioff_accel", "mean_depth365"]
N_REPEATS = 5
MODEL_NAMES = {"lr": "Logistic regression", "gb": "Gradient boosting",
               "tree": "Decision tree (entropy)"}


# ---------------------------------------------------------------- models
def _log_transform_ext(X: pd.DataFrame) -> pd.DataFrame:
    """Base transform of models.py + log(1 + x) for the skewed extra features."""
    X = _log_transform(X)
    for c in SKEWED_EXTRA:
        if c in X:
            X[c] = np.log1p(X[c])
    return X


def lr_builder(feature_set):
    if feature_set == "base":
        return logistic_regression       # identical to the stage-1 model

    def build(C):
        return make_pipeline(FunctionTransformer(_log_transform_ext), StandardScaler(),
                             LogisticRegression(alpha=1.0 / C, max_iter=2000))
    return build


def tree_builder(max_depth, min_samples_leaf):
    """ID3-style tree: splits chosen by information gain (entropy)."""
    return DecisionTreeClassifier(criterion="entropy", max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, random_state=SEED)


def tree_grid():
    for d in TREE_GRID["max_depth"]:
        for m in TREE_GRID["min_samples_leaf"]:
            yield {"max_depth": d, "min_samples_leaf": m}


def proba(model, rows, feats):
    return model.predict_proba(rows[feats])[:, 1]


def select(builder, grid, train, valid, feats, target, p_clim):
    """Validation-only hyperparameter selection (05_train_models.py rule)."""
    best = None
    for params in grid:
        model = builder(**params).fit(train[feats], train[target])
        p = proba(model, valid, feats)
        s = evaluate(valid[target], p, p_clim)
        if best is None or s["bss"] > best["scores"]["bss"] + train_mod.MIN_GAIN:
            best = {"params": params, "scores": s, "p": p, "model": model}
    return best


# ---------------------------------------------------------------- importance
def permutation_bss_drop(model, rows, feats, target, p_clim, rng):
    """Mean and std (over N_REPEATS shuffles) of the BSS drop when one feature is permuted."""
    y = rows[target].to_numpy()
    base = brier_skill(y, proba(model, rows, feats), p_clim)
    out = {}
    for f in feats:
        drops = []
        for _ in range(N_REPEATS):
            X = rows[feats].copy()
            X[f] = rng.permutation(X[f].to_numpy())
            drops.append(base - brier_skill(y, model.predict_proba(X)[:, 1], p_clim))
        out[f] = (float(np.mean(drops)), float(np.std(drops)))
    return out


def importance_rows(models, valid, target, p_clim, rng):
    feats = FEATURE_SETS["extended"]
    rows = []
    gb, lr, tree = models["gb"], models["lr"], models["tree"]
    gain = gb.booster_.feature_importance(importance_type="gain")
    for f, g in zip(feats, gain / gain.sum()):
        rows.append({"target": target, "model": "gb", "kind": "gain_share", "feature": f,
                     "value": g, "std": np.nan})
    for f, (m, s) in permutation_bss_drop(gb, valid, feats, target, p_clim, rng).items():
        rows.append({"target": target, "model": "gb", "kind": "permutation_bss_drop",
                     "feature": f, "value": m, "std": s})
    for f, c in zip(feats, lr[-1].coef_[0]):
        rows.append({"target": target, "model": "lr", "kind": "standardized_coef",
                     "feature": f, "value": c, "std": np.nan})
    for f, v in zip(feats, tree.feature_importances_):
        rows.append({"target": target, "model": "tree", "kind": "entropy_importance",
                     "feature": f, "value": v, "std": np.nan})
    return rows


def plot_importance(imp: pd.DataFrame, path):
    kinds = [("gb", "permutation_bss_drop", "GB permutation importance\n(BSS drop on validation)"),
             ("gb", "gain_share", "GB gain share"),
             ("lr", "standardized_coef", "LR standardized coefficient")]
    order = (imp[(imp.target == "y") & (imp.kind == "permutation_bss_drop")]
             .sort_values("value").feature.tolist())
    colors = ["#DD8452" if f in EXTRA_FEATURES else "#4C72B0" for f in order]
    fig, axes = plt.subplots(len(kinds), 2, figsize=(12, 15), sharey=True)
    for c, target in enumerate(TARGETS):
        for r, (model, kind, title) in enumerate(kinds):
            ax = axes[r, c]
            d = imp[(imp.target == target) & (imp.kind == kind)].set_index("feature").loc[order]
            xerr = d["std"].to_numpy() if kind == "permutation_bss_drop" else None
            ax.barh(order, d.value, xerr=xerr, color=colors)
            ax.axvline(0, color="k", lw=0.8)
            ax.set_title(f"{title}\ntarget: {TARGETS[target]}", fontsize=10)
            ax.grid(axis="x", alpha=0.3)
            ax.tick_params(axis="y", labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#4C72B0"),
               plt.Rectangle((0, 0), 1, 1, color="#DD8452")]
    fig.legend(handles, ["base feature", "extra (literature) feature"], loc="lower center",
               ncol=2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(res: pd.DataFrame, path):
    """BSS and PR-AUC on validation and test: base vs extended, raw vs mainshock target."""
    models = ["lr", "gb", "tree"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for r, metric in enumerate(["bss", "pr_auc"]):
        for c, target in enumerate(TARGETS):
            ax = axes[r, c]
            x = np.arange(len(models))
            for k, (period, fs, color) in enumerate(
                    [("validation", "base", "#9DB4D6"), ("validation", "extended", "#4C72B0"),
                     ("test", "base", "#F1B98C"), ("test", "extended", "#DD8452")]):
                vals = [res[(res.period == period) & (res.target == target)
                            & (res.feature_set == fs) & (res.model == m)][metric].iloc[0]
                        for m in models]
                bars = ax.bar(x + (k - 1.5) * 0.2, vals, 0.2, color=color,
                              label=f"{period}, {fs}")
                ax.bar_label(bars, fmt="%.4f" if metric == "bss" else "%.3f", fontsize=6,
                             padding=1, rotation=90)
            if metric == "pr_auc":
                for period, ls in [("validation", ":"), ("test", "--")]:
                    clim = res[(res.period == period) & (res.target == target)
                               & (res.model == "climatology")].pr_auc.iloc[0]
                    ax.axhline(clim, color="k", lw=0.8, ls=ls,
                               label=f"climatology ({period})")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(x, [MODEL_NAMES[m] for m in models], fontsize=9)
            ax.set_title(f"{'Brier skill score' if metric == 'bss' else 'PR-AUC'} - "
                         f"{TARGETS[target]}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- decision tree text
def leaf_calibration(tree, fit_rows, test, feats, target) -> pd.DataFrame:
    """Per leaf: forecast (positive fraction on train + valid) vs observed test frequency."""
    leaf_fit, leaf_test = tree.apply(fit_rows[feats]), tree.apply(test[feats])
    a = pd.DataFrame({"leaf": leaf_fit, "y": fit_rows[target].to_numpy()}).groupby("leaf").y \
        .agg(n_fit="size", forecast="mean")
    b = pd.DataFrame({"leaf": leaf_test, "y": test[target].to_numpy()}).groupby("leaf").y \
        .agg(n_test="size", observed_test="mean")
    out = a.join(b, how="left").fillna({"n_test": 0}).sort_values("forecast")
    out["n_test"] = out.n_test.astype(int)
    return out


def tree_text(title, tree, feats, fit_rows, test, target):
    lines = [f"=== {title} ===",
             f"depth={tree.get_depth()}, leaves={tree.get_n_leaves()}; "
             "'class: 1' means P(event) >= 0.5 - read the leaf forecasts below instead.", ""]
    lines.append(export_text(tree, feature_names=list(feats), decimals=4))
    cal = leaf_calibration(tree, fit_rows, test, feats, target)
    lines.append("Leaf forecasts (positive fraction on train+valid) vs observed test frequency:")
    lines.append(cal.to_string(float_format=lambda v: f"{v:.4f}"))
    w = cal.n_test.to_numpy()
    ok = w > 0
    lines.append(f"Test-weighted mean |forecast - observed| over leaves: "
                 f"{np.average(np.abs(cal.forecast - cal.observed_test)[ok], weights=w[ok]):.4f}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def build_table_extended():
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    cat = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    ext = add_extra_features(table, cat)
    dec = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    big = dec[dec.mag >= TARGET_MAG - 1e-9]
    assert np.array_equal(declustered_mod.weekly_target(big, ext), ext.y.to_numpy())
    ext["y_main"] = declustered_mod.weekly_target(big[big.is_mainshock.astype(bool)], ext)
    ext.to_parquet(PROCESSED_DIR / "table_extended.parquet")
    print(f"table_extended: {len(ext):,} rows, y {ext.y.mean():.3%}, y_main {ext.y_main.mean():.3%}")
    return ext


def main():
    table = build_table_extended()
    train, valid, test = time_split(table)
    fit_rows = pd.concat([train, valid])
    rng = np.random.default_rng(SEED)

    results, imp_rows, chosen, texts = [], [], {}, []
    preds = {"valid": valid[["week", "cell"]].assign(period="valid"),
             "test": test[["week", "cell"]].assign(period="test")}
    rel_test = {}
    for target in TARGETS:
        p_clim_v = predict_climatology(fit_climatology(train.assign(y=train[target])), valid)
        p_clim_t = predict_climatology(fit_climatology(fit_rows.assign(y=fit_rows[target])), test)
        for period, rows, pc in [("validation", valid, p_clim_v), ("test", test, p_clim_t)]:
            results.append({"period": period, "target": target, "feature_set": "-",
                            "model": "climatology", "params": "",
                            **evaluate(rows[target], pc, pc), "n_rows": len(rows)})
        for fs, feats in FEATURE_SETS.items():
            models_v = {}
            for m, builder, grid in [
                    ("lr", lr_builder(fs), list(train_mod.grid(train_mod.LR_GRID))),
                    ("gb", gradient_boosting, list(train_mod.grid(train_mod.GB_GRID))),
                    ("tree", tree_builder, list(tree_grid()))]:
                best = select(builder, grid, train, valid, feats, target, p_clim_v)
                model_t = builder(**best["params"]).fit(fit_rows[feats], fit_rows[target])
                p_t = proba(model_t, test, feats)
                s_t = evaluate(test[target], p_t, p_clim_t)
                for period, s, n in [("validation", best["scores"], len(valid)),
                                     ("test", s_t, len(test))]:
                    results.append({"period": period, "target": target, "feature_set": fs,
                                    "model": m, "params": json.dumps(best["params"]),
                                    **s, "n_rows": n})
                chosen[(target, fs, m)] = (best["params"], model_t)
                models_v[m] = best["model"]
                print(f"{target:6s} {fs:8s} {m:4s} {best['params']} "
                      f"valid BSS={best['scores']['bss']:.4f} PR={best['scores']['pr_auc']:.3f} | "
                      f"test BSS={s_t['bss']:.4f} ROC={s_t['roc_auc']:.3f} "
                      f"PR={s_t['pr_auc']:.3f}", flush=True)
                if target == "y" and fs == "extended":
                    preds["valid"][f"p_{m}_extended"] = best["p"]
                    preds["test"][f"p_{m}_extended"] = p_t
                    rel_test[MODEL_NAMES[m] + " (extended)"] = p_t
            if fs == "extended":
                imp_rows += importance_rows(models_v, valid, target, p_clim_v, rng)
        if target == "y":
            rel_test = {"Climatology": p_clim_t, **rel_test}

    res = pd.DataFrame(results)
    res.to_csv(RESULTS_DIR / "extended_features_results.csv", index=False)
    pd.concat([preds["valid"], preds["test"]], ignore_index=True) \
        .to_parquet(PROCESSED_DIR / "pred_extended.parquet")
    show = res.pivot_table(index=["target", "feature_set", "model"], columns="period",
                           values=["bss", "roc_auc", "pr_auc"])
    print("\n" + show.round(4).to_string())

    # --- reproduction check: base features + raw target = stage-1 results
    with open(RESULTS_DIR / "selected_params.json") as f:
        stage1 = json.load(f)
    for m, name in [("lr", "Logistic regression"), ("gb", "Gradient boosting")]:
        assert chosen[("y", "base", m)][0] == stage1[name], f"{m}: different params selected"
    for period, file in [("validation", "validation_results.csv"), ("test", "test_results.csv")]:
        ref = pd.read_csv(RESULTS_DIR / file, index_col="model")
        for m, name in [("lr", "Logistic regression"), ("gb", "Gradient boosting"),
                        ("climatology", "Climatology")]:
            r = res[(res.period == period) & (res.target == "y") & (res.model == m)
                    & (res.feature_set.isin(["base", "-"]))].iloc[0]
            d = max(abs(r[k] - ref.loc[name, k]) for k in ["bss", "roc_auc", "pr_auc"])
            print(f"Reproduction {period:10s} {m:11s}: max abs diff {d:.2e}")
            assert d < 1e-9

    # --- feature importance
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    for target in TARGETS:
        top = imp[(imp.target == target) & (imp.kind == "permutation_bss_drop")] \
            .nlargest(8, "value")
        print(f"\nTop GB permutation importance ({target}):\n"
              + top[["feature", "value", "std"]].round(5).to_string(index=False))
    plot_importance(imp, FIGURES_DIR / "13_feature_importance.png")
    plot_comparison(res, FIGURES_DIR / "13_extended_comparison.png")
    plot_reliability(rel_test, test.y, FIGURES_DIR / "13_reliability_extended.png",
                     "Reliability on test, extended features (raw target)")

    # --- decision tree rules and plots
    feats = FEATURE_SETS["extended"]
    for target in TARGETS:
        params, tree = chosen[(target, "extended", "tree")]
        texts.append(tree_text(f"Selected tree, target {target} ({TARGETS[target]}), "
                               f"params {params}, fit on train+valid", tree, feats,
                               fit_rows, test, target))
        small = tree_builder(3, params["min_samples_leaf"]).fit(fit_rows[feats],
                                                                fit_rows[target])
        if params["max_depth"] > 3:
            texts.append(tree_text(f"Readable tree (max_depth=3), target {target}, "
                                   f"min_samples_leaf={params['min_samples_leaf']}, "
                                   "fit on train+valid", small, feats, fit_rows, test, target))
        else:
            texts.append(f"(Readable depth-3 tree for target {target} = the selected tree "
                         "above.)\n")
        fig, ax = plt.subplots(figsize=(22, 9))
        plot_tree(small, feature_names=feats, class_names=["no event", "event"], filled=True,
                  proportion=True, rounded=True, precision=3, fontsize=9, ax=ax)
        ax.set_title(f"Entropy decision tree, depth 3 - target: {TARGETS[target]} "
                     "(value = [P(no event), P(event)] in the leaf, train+valid)")
        fig.tight_layout()
        suffix = "" if target == "y" else "_mainshock"
        fig.savefig(FIGURES_DIR / f"13_decision_tree{suffix}.png", dpi=110)
        plt.close(fig)
    (RESULTS_DIR / "decision_tree_rules.txt").write_text("\n".join(texts))


if __name__ == "__main__":
    main()
