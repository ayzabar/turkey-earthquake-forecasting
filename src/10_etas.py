"""Step 10: ETAS benchmark (hypothesis H2: can the ML models beat a physics-based model?).

Fits the space-time ETAS model of src/etas.py by maximum likelihood and turns it into
the same weekly cell forecasts as the ML models (P(M >= 4 in [t, t + 7 days))).
Same logic as the ML side:
  fit "train"        targets 2005-01-01 .. 2016-01-01  -> forecasts for the validation weeks
  fit "train_valid"  targets 2005-01-01 .. 2020-01-01  -> forecasts for the test weeks
Events with M >= Mc = 3.2 from 2000 onwards are used as triggers (earlier ones only
trigger, they are not fitted). For each fit:
  * background map: Gardner-Knopoff declustering re-run on the catalog CUT at the end of
    the fit period (so no later earthquake decides what counts as a mainshock), mainshocks
    of the fit period, Gaussian smoothing (20 km) + 2 % uniform floor;
  * b-value: Aki-Utsu estimate from the fit period (M >= Mc);
  * forecasts: expected M >= Mc count per cell and week from events strictly before the
    week start (first-order: no aftershocks of events inside the forecast week), scaled to
    M >= 4 with Gutenberg-Richter, P = 1 - exp(-N_4). No recalibration.

Evaluation: evaluate(y, p_etas, p_clim) on validation and test (climatology fitted as in
05/07), and on the mainshock target y_main (M >= 4 Gardner-Knopoff mainshock in the week,
defined exactly as in 09_declustered.py) with a climatology fitted on y_main.
The "ETAS background only" rows use just mu * u (no triggering) for comparison.

Inputs:
  data/processed/catalog_clean.parquet, data/processed/catalog_declustered.parquet,
  data/processed/table.parquet, data/processed/test_predictions.parquet (LR, for plots)
Outputs:
  results/etas_params.json, results/etas_results.csv, data/processed/pred_etas.parquet
  results/figures/11_reliability_etas_validation.png, 11_reliability_etas_test.png,
  results/figures/11_kahramanmaras_etas.png, results/figures/11_etas_kernels.png
"""
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import etas
from config import (CELL_DEG, FEATURE_MC, FIGURES_DIR, HISTORY_START, HORIZON_DAYS,
                    PROCESSED_DIR, REGION, RESULTS_DIR, TARGET_MAG, TEST_START, TRAIN_START,
                    VALID_START)
from declustering import gardner_knopoff
from evaluation import (evaluate, fit_climatology, plot_reliability, predict_climatology,
                        reliability_table, time_split)

_spec = importlib.util.spec_from_file_location("declustered",
                                               Path(__file__).with_name("09_declustered.py"))
declustered_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(declustered_mod)

EPS = 1e-9
ORIGIN = pd.Timestamp(HISTORY_START)
BANDWIDTH_KM, FLOOR = 20.0, 0.02
FITS = [("train", TRAIN_START, VALID_START, "valid"),
        ("train_valid", TRAIN_START, TEST_START, "test")]
KAHRAMANMARAS = {"i_lat": 2, "i_lon": 12, "start": "2022-10-01", "end": "2023-07-31"}


def days(ts) -> np.ndarray:
    """Timestamps -> days since HISTORY_START (float)."""
    return np.asarray((pd.to_datetime(ts) - ORIGIN) / pd.Timedelta(days=1), float)


def cell_bounds(rows: pd.DataFrame) -> pd.DataFrame:
    cells = rows[["cell", "i_lat", "i_lon"]].drop_duplicates().sort_values("cell")
    cells["lat0"] = REGION["lat_min"] + cells.i_lat * CELL_DEG
    cells["lon0"] = REGION["lon_min"] + cells.i_lon * CELL_DEG
    cells["lat1"], cells["lon1"] = cells.lat0 + CELL_DEG, cells.lon0 + CELL_DEG
    return cells.reset_index(drop=True)


def background_map(cat_mc: pd.DataFrame, t1, t2) -> tuple:
    """Gardner-Knopoff on the catalog up to t2 only, then smoothed mainshocks in [t1, t2)."""
    sub = cat_mc[cat_mc.time < t2]
    main = sub[gardner_knopoff(sub).is_mainshock.to_numpy()]
    main = main[main.time >= t1]
    return etas.BackgroundMap(main.lat, main.lon, REGION, bandwidth_km=BANDWIDTH_KM,
                              floor=FLOOR), len(main)


def run_fit(name, t1, t2, cat_mc, cat):
    """Fits ETAS on targets in [t1, t2). Returns (summary dict, params, b, background map)."""
    bg, n_main = background_map(cat_mc, t1, t2)
    fit_period = cat[(cat.time >= t1) & (cat.time < t2)]
    b = float(etas.b_value_aki(fit_period.mag, FEATURE_MC))
    data = etas.prepare_fit_data(days(cat.time), cat.lat, cat.lon, cat.mag - FEATURE_MC,
                                 float(days(t1)), float(days(t2)), REGION, bg.density)
    res = etas.fit(data)
    par = res["params"]
    summary = {
        "target_window": [t1, t2], "n_target_events": data["n_targets"],
        "n_trigger_events": data["n_triggers"], "n_pairs": int(len(data["pair_dt"])),
        "n_background_mainshocks": n_main,
        "params": {k: float(v) for k, v in par.items()},
        "loglik": float(res["loglik"]), "converged": res["converged"],
        "message": res["message"], "n_iter": res["n_iter"], "n_eval": res["n_eval"],
        "fit_seconds": round(res["seconds"], 1), "b_value": b,
        "branching_ratio": float(etas.branching_ratio(par, b)),
        "expected_background_fraction": float(par["mu"] * data["T"] / data["n_targets"]),
    }
    print(f"\nFit '{name}' [{t1}, {t2}): {data['n_targets']:,} target events, "
          f"{data['n_triggers']:,} triggers, {len(data['pair_dt']):,} pairs, "
          f"{res['seconds']:.0f} s, {res['n_iter']} iterations, converged={res['converged']}")
    print("  " + ", ".join(f"{k}={v:.4g}" for k, v in par.items()))
    print(f"  logL={res['loglik']:.1f}  b={b:.3f}  branching ratio={summary['branching_ratio']:.3f}"
          f"  background share={summary['expected_background_fraction']:.1%}")
    return summary, par, b, bg


def forecast(rows, par, b, bg, cat):
    """ETAS probabilities for the table rows (one period)."""
    cells = cell_bounds(rows)
    weeks = np.sort(rows.week.unique())
    bounds = {k: cells[k].to_numpy(float) for k in ("lat0", "lat1", "lon0", "lon1")}
    bg_frac = bg.cell_fraction(bounds["lat0"], bounds["lat1"], bounds["lon0"], bounds["lon1"])
    total, background = etas.expected_counts(par, days(cat.time), cat.lat, cat.lon,
                                             cat.mag - FEATURE_MC, days(weeks), bounds,
                                             bg_frac, horizon=HORIZON_DAYS)
    w_idx = pd.Index(weeks).get_indexer(rows.week)
    c_idx = pd.Index(cells.cell).get_indexer(rows.cell)
    n_mc = total[w_idx, c_idx]
    return (n_mc, etas.probability_above(n_mc, b, FEATURE_MC, TARGET_MAG),
            etas.probability_above(background[w_idx, c_idx], b, FEATURE_MC, TARGET_MAG))


def plot_kahramanmaras(pred: pd.DataFrame, path):
    k = KAHRAMANMARAS
    lr = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    sel = lambda d: d[(d.i_lat == k["i_lat"]) & (d.i_lon == k["i_lon"]) & (d.week >= k["start"])
                      & (d.week <= k["end"])].sort_values("week")
    e, m = sel(pred), sel(lr)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.step(e.week, e.p_etas, where="post", label="ETAS", color="#C44E52", lw=2)
    ax.step(m.week, m.p_logistic_regression, where="post", label="Logistic regression",
            color="#4C72B0", lw=1.5)
    ax.step(m.week, m.p_climatology, where="post", label="Climatology", color="grey", lw=1,
            ls="--")
    pos = e[e.y == 1]
    ax.scatter(pos.week + pd.Timedelta(days=3.5), np.full(len(pos), 1.3), marker="v",
               color="k", s=25, label="Week with M≥4 in the cell")
    ax.axvline(pd.Timestamp("2023-02-06 01:17"), color="k", lw=0.8, ls=":")
    ax.text(pd.Timestamp("2023-02-08"), 2e-3, "6 Feb 2023\nMw 7.8", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.6)
    ax.set_ylabel("Forecast P(M≥4 in the week)")
    ax.set_title("Kahramanmaraş mainshock cell (37–38°N, 37–38°E): weekly forecasts")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_kernels(fits: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.logspace(-3, np.log10(etas.T_CUT), 200)
    mags = np.linspace(FEATURE_MC, 7.8, 100)
    for (name, f), color in zip(fits.items(), ["#4C72B0", "#C44E52"]):
        p = f["params"]
        axes[0].loglog(x, etas.omori_pdf(x, p["c"], p["p"]), color=color,
                       label=f"{name}: c={p['c']:.3g} d, p={p['p']:.2f}")
        k = etas.productivity(mags - FEATURE_MC, p["K"], p["alpha"])
        axes[1].semilogy(mags, k, color=color,
                         label=f"{name}: K={p['K']:.3g}, α={p['alpha']:.2f}")
    axes[0].set_xlabel("Time since the earthquake (days)")
    axes[0].set_ylabel("g(t)  (fraction of aftershocks per day)")
    axes[0].set_title("Fitted Omori-Utsu decay")
    axes[1].set_xlabel("Magnitude of the triggering earthquake")
    axes[1].set_ylabel(f"k(M): expected direct aftershocks with M≥{FEATURE_MC}")
    axes[1].set_title("Fitted productivity")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    raw = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    cat_mc = raw[raw.mag >= FEATURE_MC - EPS].reset_index(drop=True)      # 1998+, for GK
    cat = cat_mc[cat_mc.time >= HISTORY_START].reset_index(drop=True)     # ETAS events
    inside = (cat.lat.between(REGION["lat_min"], REGION["lat_max"])
              & cat.lon.between(REGION["lon_min"], REGION["lon_max"]))
    assert inside.all()

    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    dec = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    big = dec[dec.mag >= TARGET_MAG - EPS]
    table["y_main"] = declustered_mod.weekly_target(big[big.is_mainshock.astype(bool)], table)
    train, valid, test = time_split(table)
    clim_fit = {"valid": train, "test": pd.concat([train, valid])}
    eval_rows = {"valid": valid, "test": test}

    fits, preds, rows = {}, [], []
    for name, t1, t2, period in FITS:
        summary, par, b, bg = run_fit(name, t1, t2, cat_mc, cat)
        fits[name] = summary
        ev = eval_rows[period]
        n_mc, p, p_bg = forecast(ev, par, b, bg, cat)
        preds.append(ev[["week", "cell", "i_lat", "i_lon", "y", "y_main"]].assign(
            period=period, n_expected_mc=n_mc, p_etas=p, p_etas_background=p_bg))
        for target in ["y", "y_main"]:
            fit_rows = clim_fit[period].assign(y=clim_fit[period][target])
            p_clim = predict_climatology(fit_climatology(fit_rows), ev)
            y = ev[target].to_numpy()
            for model, fc in [("ETAS", p), ("ETAS background only", p_bg),
                              ("Climatology", p_clim)]:
                rows.append({"period": "validation" if period == "valid" else "test",
                             "target": "raw" if target == "y" else "mainshock",
                             "model": model, **evaluate(y, fc, p_clim),
                             "n_rows": len(y)})
        # Calibration summary
        rel = reliability_table(ev.y, p)
        print(f"  {period}: mean ETAS forecast {p.mean():.4f} vs event rate {ev.y.mean():.4f} "
              f"(ratio {p.mean() / ev.y.mean():.2f})")
        print("  reliability (deciles):\n" + rel.round(4).to_string())

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "etas_results.csv", index=False)
    print("\n" + results.drop(columns="brier").round(4).to_string(index=False))

    pred = pd.concat(preds, ignore_index=True)
    pred[["week", "cell", "period", "p_etas", "y", "y_main", "p_etas_background",
          "n_expected_mc", "i_lat", "i_lon"]].to_parquet(PROCESSED_DIR / "pred_etas.parquet")
    meta = {"model": "space-time ETAS (see src/etas.py)", "mc": FEATURE_MC,
            "time_cut_days": etas.T_CUT, "distance_cut_km": etas.R_CUT,
            "background": {"bandwidth_km": BANDWIDTH_KM, "uniform_floor": FLOOR,
                           "source": "Gardner-Knopoff mainshocks of the fit period, "
                                     "declustering run on the catalog cut at the fit end"},
            "fits": fits}
    with open(RESULTS_DIR / "etas_params.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Figures
    lr = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    for period, label, fname in [("valid", "validation (2016–2019)", "validation"),
                                 ("test", "test (2020–2026)", "test")]:
        ev = eval_rows[period]
        pe = pred[pred.period == period]
        fc = {"ETAS": pe.p_etas.to_numpy(),
              "Climatology": predict_climatology(fit_climatology(clim_fit[period]), ev)}
        if period == "test":
            m = ev[["week", "cell"]].merge(lr, on=["week", "cell"], how="left")
            fc["Logistic regression"] = m.p_logistic_regression.to_numpy()
        plot_reliability(fc, ev.y, FIGURES_DIR / f"11_reliability_etas_{fname}.png",
                         f"Reliability on {label}")
    plot_kahramanmaras(pred[pred.period == "test"], FIGURES_DIR / "11_kahramanmaras_etas.png")
    plot_kernels({"fit 2005–2015": fits["train"], "fit 2005–2019": fits["train_valid"]},
                 FIGURES_DIR / "11_etas_kernels.png")


if __name__ == "__main__":
    main()
