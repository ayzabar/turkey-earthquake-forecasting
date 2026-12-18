"""Step 25: Climatology floor for quiet cells - turning the error analysis into a fix
without re-using the test period for design.

POST-HOC ANALYSIS. The weakness treated here was found on the TEST period by
23_error_analysis.py: for weeks with a Gardner-Knopoff mainshock M >= 4 in a cell that was
quiet in the previous 30 days (n30 == 0), logistic regression (LR) ranks the cell lower
than climatology does (test: 6 % of these cell-weeks are in the weekly top 10 % with LR,
22 % with climatology). LR pushes recently quiet cells below their long-term rate.
Designing and judging a fix on the same test period would be test-set snooping, so this
script follows a fixed protocol:

1. Check the weakness BEFORE 2020. The quiet-cell mainshock rank analysis of
   23_error_analysis.rank_analysis is repeated (same function, imported) on
     a) the validation period 2016-2019 (pred_baselines.parquet, period 'valid';
        models fit on 2005-2015), and
     b) the walk-forward forecasts of 2010-2019 (pred_walk_forward.parquet; models refit
        every January on all earlier data), which has more events.
   The share of quiet-cell mainshock weeks in the weekly top 10 % (LR minus climatology)
   gets a 4-week block bootstrap interval. The test-period numbers of step 23 are
   recomputed only as a reproduction check.
2. Design the fix on VALIDATION ONLY. Two one-parameter candidates:
     floor:   p = max(p_LR, f * p_clim),        f in {0, 0.1, ..., 1.0}
     mixture: p = (1 - w) * p_LR + w * p_clim,  w in {0, 0.1, ..., 1.0}
   Selection rule (fixed before any test number was computed): the candidate and value
   with the LOWEST VALIDATION BRIER SCORE ON THE RAW TARGET y (ties: floor before mixture,
   then the smaller value). f = 0 and w = 0 are plain LR, so "no change" can win.
   Also reported for every grid point, but NOT used for selection: validation BSS on the
   mainshock target y_main (the same rule applied to the mainshock models
   p_logistic_regression__main and p_climatology__main, reference p_climatology__main, as
   in 09_declustered / 11_evaluation_extended), the quiet-cell mainshock ranks, and the
   walk-forward 2010-2019 BSS of the same rule (stability check only).
3. Apply ONCE to the test period (2020-01-06 onwards) with the selected value, using the
   test-period LR and climatology of pred_baselines.parquet (fit on 2005-2019). Reported:
   BSS on y and on y_main, block bootstrap (4-week blocks, 1000 replicates) 95 % interval
   of the BSS difference to LR, and the quiet-cell mainshock rank metrics.

In two sentences: LR sometimes gives a cell that has been quiet for a month a lower
probability than its long-term average, and real mainshocks then happen in such cells.
The floor never lets the LR forecast drop below a fraction f of the cell's climatology,
and f is chosen on 2016-2019 data only.

Inputs:
  data/processed/pred_baselines.parquet, pred_walk_forward.parquet, table.parquet
Outputs:
  results/quiet_floor_validation.csv   grid: candidate x value (validation; wf 2010-2019)
  results/quiet_floor_results.csv      pre-2020 diagnosis, selection, final test result
  results/figures/26_quiet_floor_validation.png, 26_quiet_floor_ranks.png
  data/processed/pred_floor.parquet    week, cell, period, y, y_main, p_lr_floor
                                       (p_lr_mixture if the mixture is selected)

Run from src/:  ../.venv/bin/python 25_quiet_cell_floor.py
"""
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics_extra as mx
from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from evaluation import brier, brier_skill

_spec = importlib.util.spec_from_file_location(
    "error_analysis", Path(__file__).with_name("23_error_analysis.py"))
ea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ea)

GRID = np.round(np.arange(0, 1.0001, 0.1), 1)
CANDIDATES = ["floor", "mixture"]
BLOCK_WEEKS = 4
N_BOOT = 1000
QUIET_GROUP = "mainshock week, n30 == 0"
BLUE, ORANGE, AQUA, GREY = ea.BLUE, ea.ORANGE, ea.AQUA, "#7f7f7f"


# --------------------------------------------------------------------------- data
def apply_fix(candidate: str, value: float, p_lr, p_clim) -> np.ndarray:
    p_lr, p_clim = np.asarray(p_lr, float), np.asarray(p_clim, float)
    if candidate == "floor":
        return np.maximum(p_lr, value * p_clim)
    if candidate == "mixture":
        return (1 - value) * p_lr + value * p_clim
    raise ValueError(candidate)


def add_n30(df: pd.DataFrame) -> pd.DataFrame:
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")[["week", "cell", "n30"]]
    out = df.merge(table, on=["week", "cell"], how="left", validate="1:1")
    assert out.n30.notna().all()
    return out


def load_baselines() -> dict:
    base = add_n30(pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet"))
    return {p: base[base.period == p].reset_index(drop=True) for p in ["valid", "test"]}


def load_walk_forward() -> pd.DataFrame:
    """Walk-forward 2010-2019, renamed to the pred_baselines column names."""
    wf = pd.read_parquet(PROCESSED_DIR / "pred_walk_forward.parquet")
    wf = wf[wf.week < pd.Timestamp("2020-01-01")].rename(columns={
        "p_climatology_wf": "p_climatology", "p_lr_wf": "p_logistic_regression",
        "p_climatology_main_wf": "p_climatology__main",
        "p_lr_main_wf": "p_logistic_regression__main"})
    keep = ["week", "cell", "y", "y_main", "p_climatology", "p_logistic_regression",
            "p_climatology__main", "p_logistic_regression__main"]
    return add_n30(wf[keep]).reset_index(drop=True)


# --------------------------------------------------------------------------- ranks
def ranks(df: pd.DataFrame, models: dict):
    """23_error_analysis.rank_analysis with another set of forecast columns."""
    saved = ea.RANK_MODELS
    ea.RANK_MODELS = models
    try:
        return ea.rank_analysis(df.copy())
    finally:
        ea.RANK_MODELS = saved


def quiet_top10_diff_ci(pos: pd.DataFrame, all_weeks, col_a: str, col_b: str) -> dict:
    """Quiet-cell mainshock weeks: share in the weekly top 10 % with forecast a minus with
    forecast b, with a 4-week block bootstrap interval (blocks over all weeks of the
    period, so empty blocks are drawn too)."""
    q = pos[(pos.y_main == 1) & (pos.n30 == 0)]
    top = 1 - ea.TOP_SHARE
    a = (q["rank_" + col_a] > top).to_numpy(float)
    b = (q["rank_" + col_b] > top).to_numpy(float)
    weeks = np.sort(pd.unique(pd.Series(all_weeks)))
    block_of_week = pd.Series(mx.week_blocks(weeks, BLOCK_WEEKS), index=weeks)
    n_blocks = int(block_of_week.max()) + 1
    rb = block_of_week.loc[q.week.to_numpy()].to_numpy()
    rng = np.random.default_rng(mx.SEED)
    diffs = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)[rb]
        if w.sum() > 0:
            diffs.append((w @ a - w @ b) / w.sum())
    diffs = np.array(diffs)
    return {"n": len(q), "share_a": a.mean(), "share_b": b.mean(), "diff": a.mean() - b.mean(),
            "ci_low": np.quantile(diffs, 0.025), "ci_high": np.quantile(diffs, 0.975),
            "p_le0": float((diffs <= 0).mean())}


# --------------------------------------------------------------------------- scoring
def score(df: pd.DataFrame, candidate: str, value: float) -> dict:
    p = apply_fix(candidate, value, df.p_logistic_regression, df.p_climatology)
    pm = apply_fix(candidate, value, df.p_logistic_regression__main, df.p_climatology__main)
    d = df.assign(p_fix=p)
    rk, _ = ranks(d, {"fix": "p_fix"})
    rq = rk[rk.group == QUIET_GROUP].iloc[0]
    return {"brier_y": brier(df.y, p), "bss_y": brier_skill(df.y, p, df.p_climatology),
            "bss_y_main": brier_skill(df.y_main, pm, df.p_climatology__main),
            "quiet_main_n": int(rq.n), "quiet_main_median_pct": rq.median_percentile,
            "quiet_main_top10": rq.share_top10pct,
            "share_rows_changed": float(np.mean(p != df.p_logistic_regression.to_numpy()))}


def grid_table(valid: pd.DataFrame, wf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cand in CANDIDATES:
        for v in GRID:
            s = score(valid, cand, v)
            w = score(wf, cand, v)
            rows.append({"candidate": cand, "value": v, **{f"valid_{k}": x for k, x in s.items()},
                         "wf2010_2019_bss_y": w["bss_y"], "wf2010_2019_bss_y_main": w["bss_y_main"],
                         "wf2010_2019_quiet_main_top10": w["quiet_main_top10"]})
    return pd.DataFrame(rows)


def select(grid: pd.DataFrame) -> tuple[str, float]:
    """Lowest validation Brier on y; ties -> floor first, then the smaller value."""
    g = grid.assign(order=grid.candidate.map({c: i for i, c in enumerate(CANDIDATES)}))
    best = g.sort_values(["valid_brier_y", "order", "value"], kind="mergesort").iloc[0]
    return best.candidate, float(best.value)


def period_bootstrap(test: pd.DataFrame, cand: str, value: float, target: str) -> pd.DataFrame:
    """BSS of climatology, LR and the fixed LR with block bootstrap intervals (paired)."""
    sfx = "" if target == "y" else "__main"
    p_lr = test["p_logistic_regression" + sfx].to_numpy()
    p_clim = test["p_climatology" + sfx].to_numpy()
    fc = {"climatology": p_clim, "LR": p_lr, "LR fixed": apply_fix(cand, value, p_lr, p_clim)}
    y = test[target].to_numpy()
    boot = mx.block_bootstrap(y, fc, "climatology", test.week, BLOCK_WEEKS, N_BOOT)
    point = {m: {"bss": brier_skill(y, p, p_clim)} for m, p in fc.items()}
    out = mx.summarise_bootstrap(boot, point, [("LR fixed", "LR"), ("LR", "climatology"),
                                               ("LR fixed", "climatology")], metrics=["bss"])
    return out.assign(target=target)


# --------------------------------------------------------------------------- figures
def plot_validation(grid: pd.DataFrame, cand: str, value: float, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    panels = [("valid_bss_y", "Validation BSS, raw target y\n(selection: lowest Brier = highest BSS)"),
              ("valid_bss_y_main", "Validation BSS, mainshock target y_main\n(reported, not used)"),
              ("valid_quiet_main_top10", "Quiet-cell mainshock weeks in weekly top 10%\n"
                                         "(validation; reported, not used)")]
    styles = {"floor": (BLUE, "o", "floor  max(p_LR, f * p_clim)"),
              "mixture": (ORANGE, "s", "mixture  (1-w) p_LR + w p_clim")}
    for ax, (col, title) in zip(axes, panels):
        for c in CANDIDATES:
            g = grid[grid.candidate == c]
            color, marker, label = styles[c]
            ax.plot(g.value, g[col], marker=marker, color=color, label=label, ms=5)
        sel = grid[(grid.candidate == cand) & np.isclose(grid.value, value)].iloc[0]
        ax.scatter([value], [sel[col]], s=160, facecolors="none", edgecolors="k", lw=1.5,
                   zorder=5, label=f"selected: {cand} = {value:.1f}")
        if col.startswith("valid_bss"):
            ax.axhline(0, color=GREY, lw=0.8, ls=":")
        ax.set_xlabel("Parameter f (floor) or w (mixture); 0 = plain LR")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("BSS vs climatology")
    axes[1].set_ylabel("BSS vs mainshock climatology")
    axes[2].set_ylabel("Share")
    axes[0].legend(fontsize=8)
    fig.suptitle("Climatology floor / mixture for logistic regression: parameter chosen on "
                 "validation 2016-2019 only", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ranks(pos_by_period: dict, labels: dict, path):
    fig, axes = plt.subplots(1, len(pos_by_period), figsize=(14, 4.4), sharey=True)
    bins = np.linspace(0, 1, 11)
    colors = [GREY, BLUE, AQUA]
    for ax, (period, pos) in zip(axes, pos_by_period.items()):
        q = pos[(pos.y_main == 1) & (pos.n30 == 0)]
        width = 0.03
        for k, ((name, col), c) in enumerate(zip(labels.items(), colors)):
            v = q["rank_" + col]
            frac = np.histogram(v, bins=bins)[0] / len(v)
            ax.bar(bins[:-1] + 0.05 + (k - 1) * width, frac, width * 0.95, color=c,
                   label=f"{name}: median {v.median():.2f}, top 10% {np.mean(v > 0.9):.0%}")
        ax.axhline(0.1, color="k", lw=0.8, ls=":")
        ax.set_xlabel("Percentile of the forecast among the 136 cells that week")
        ax.set_title(f"{period} (n = {len(q)} quiet-cell mainshock weeks)", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Share of quiet-cell mainshock weeks")
    fig.suptitle("Rank of cells with a mainshock M>=4 and no event in the previous 30 days "
                 "(1 = highest forecast; dotted = random)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    data = load_baselines()
    valid, test = data["valid"], data["test"]
    wf = load_walk_forward()
    base_models = {"Climatology": "p_climatology", "Logistic regression": "p_logistic_regression"}
    res = []

    # 1. diagnosis before 2020 (+ reproduction check on test)
    print("1. Quiet-cell mainshock weeks (n30 == 0): weekly top-10% share, LR vs climatology")
    for label, df in [("valid_2016_2019", valid), ("walk_forward_2010_2019", wf),
                      ("test_2020_2026 (step 23, reference)", test)]:
        rk, pos = ranks(df, base_models)
        for _, r in rk.iterrows():
            for m in ["n", "median_percentile", "share_top10pct", "share_bottom50pct"]:
                res.append({"section": "diagnosis", "period": label, "model": r.model,
                            "group": r.group, "metric": m, "value": r[m]})
        d = quiet_top10_diff_ci(pos, df.week, "p_logistic_regression", "p_climatology")
        res.append({"section": "diagnosis", "period": label,
                    "model": "Logistic regression - Climatology", "group": QUIET_GROUP,
                    "metric": "share_top10pct_diff", "value": d["diff"], "ci_low": d["ci_low"],
                    "ci_high": d["ci_high"], "p_le0": d["p_le0"]})
        print(f"  {label:38s} n={d['n']:3d}  LR {d['share_a']:.1%}  clim {d['share_b']:.1%}  "
              f"diff {d['diff']:+.1%} [{d['ci_low']:+.1%}, {d['ci_high']:+.1%}]")
        q = rk[rk.group == QUIET_GROUP].set_index("model")
        print(f"  {'':38s} median percentile LR {q.loc['Logistic regression', 'median_percentile']:.2f}"
              f"  clim {q.loc['Climatology', 'median_percentile']:.2f}")
        if label.startswith("test"):
            ref = pd.read_csv(RESULTS_DIR / "error_analysis_rank.csv")
            ref = ref[ref.model.isin(base_models)].set_index(["model", "group"])
            mine = rk.set_index(["model", "group"]).loc[ref.index]
            assert np.allclose(mine.share_top10pct, ref.share_top10pct), "step 23 not reproduced"
            print("  (test numbers reproduce results/error_analysis_rank.csv)")

    # 2. grid on validation
    grid = grid_table(valid, wf)
    grid.to_csv(RESULTS_DIR / "quiet_floor_validation.csv", index=False)
    cand, value = select(grid)
    name = "p_lr_floor" if cand == "floor" else "p_lr_mixture"
    print("\n2. Validation grid (selection = lowest Brier on y)")
    print(grid[["candidate", "value", "valid_brier_y", "valid_bss_y", "valid_bss_y_main",
                "valid_quiet_main_top10", "valid_share_rows_changed",
                "wf2010_2019_bss_y"]].round(5).to_string(index=False))
    print(f"  selected: {cand} = {value:.1f}  -> column {name}")
    res.append({"section": "selection", "period": "valid_2016_2019", "model": cand,
                "group": "", "metric": "selected_value", "value": value})
    if value == 0:
        print("  NOTE: the selected value is 0, i.e. plain LR (the fix does not help on validation)")
    # size of the validation gain of the selected value (after selection, so the interval
    # is optimistic: the best of 21 grid points was picked on these same weeks)
    for target in ["y", "y_main"]:
        s = period_bootstrap(valid, cand, value, target)
        r = s[(s.kind == "difference") & (s.name == "LR fixed - LR")].iloc[0]
        res.append({"section": "selection", "period": "valid_2016_2019", "model": r["name"],
                    "group": f"target {target}", "metric": "bss_diff", "value": r.estimate,
                    "ci_low": r.ci_low, "ci_high": r.ci_high, "p_le0": r.p_le0})
        print(f"  validation BSS gain over LR, target {target}: {r.estimate:+.5f} "
              f"[{r.ci_low:+.5f}, {r.ci_high:+.5f}] (optimistic: selected on these weeks)")

    # 3. test, applied once
    print(f"\n3. Test period, applied once ({cand} = {value:.1f}; POST-HOC, parameter from validation)")
    for target in ["y", "y_main"]:
        s = period_bootstrap(test, cand, value, target)
        for _, r in s.iterrows():
            res.append({"section": "test_final", "period": "test_2020_2026", "model": r["name"],
                        "group": f"target {target}", "metric": "bss" if r.kind == "model"
                        else "bss_diff", "value": r.estimate, "ci_low": r.ci_low,
                        "ci_high": r.ci_high, "p_le0": r.p_le0})
        print(f"  target {target}:")
        print(s[["kind", "name", "estimate", "ci_low", "ci_high"]].round(4).to_string(index=False))

    pos_by_period = {}
    fixed_models = {"Climatology": "p_climatology", "Logistic regression": "p_logistic_regression",
                    f"LR {cand} {value:.1f}": "p_fix"}
    for label, df in [("Validation 2016-2019", valid), ("Test 2020-2026", test)]:
        d = df.assign(p_fix=apply_fix(cand, value, df.p_logistic_regression, df.p_climatology))
        rk, pos = ranks(d, fixed_models)
        pos_by_period[label] = pos
        sec = "test_final" if label.startswith("Test") else "selection"
        for _, r in rk[rk.group.isin([QUIET_GROUP, "all positives", "mainshock week"])].iterrows():
            for m in ["n", "median_percentile", "share_top10pct", "share_bottom50pct"]:
                res.append({"section": sec, "period": label, "model": r.model, "group": r.group,
                            "metric": m, "value": r[m]})
        q = rk[rk.group == QUIET_GROUP].set_index("model")
        a = rk[rk.group == "all positives"].set_index("model")
        print(f"  {label}: quiet-cell mainshock top-10% share "
              + ", ".join(f"{m} {q.loc[m, 'share_top10pct']:.1%}" for m in fixed_models)
              + " | all positives top-10% "
              + ", ".join(f"{m} {a.loc[m, 'share_top10pct']:.1%}" for m in fixed_models))
        if label.startswith("Test"):
            d2 = quiet_top10_diff_ci(pos, df.week, "p_fix", "p_logistic_regression")
            res.append({"section": "test_final", "period": "test_2020_2026",
                        "model": "LR fixed - Logistic regression", "group": QUIET_GROUP,
                        "metric": "share_top10pct_diff", "value": d2["diff"],
                        "ci_low": d2["ci_low"], "ci_high": d2["ci_high"], "p_le0": d2["p_le0"]})
    pd.DataFrame(res).to_csv(RESULTS_DIR / "quiet_floor_results.csv", index=False)

    plot_validation(grid, cand, value, FIGURES_DIR / "26_quiet_floor_validation.png")
    plot_ranks(pos_by_period, fixed_models, FIGURES_DIR / "26_quiet_floor_ranks.png")

    out = pd.concat([df[["week", "cell", "period", "y", "y_main"]].assign(
        **{name: apply_fix(cand, value, df.p_logistic_regression, df.p_climatology)})
        for df in (valid, test)], ignore_index=True)
    out.to_parquet(PROCESSED_DIR / "pred_floor.parquet", index=False)
    print(f"\nWrote pred_floor.parquet ({len(out):,} rows, column {name}), "
          "quiet_floor_validation.csv, quiet_floor_results.csv, 26_quiet_floor_*.png")


if __name__ == "__main__":
    main()
