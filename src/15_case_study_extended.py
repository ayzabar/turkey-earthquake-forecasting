"""Step 15: Extended case study of the 6 February 2023 Kahramanmaras earthquakes.

Uses only the frozen forecasts that were already produced (no model is refit):
  climatology, logistic regression (LR), gradient boosting (GB)  -> pred_baselines.parquet
  ETAS (first-order, fit on train + validation)                  -> pred_etas.parquet
2023-02-06 is a Monday: that week's forecast was issued at 00:00 UTC, ~1 h before the
Mw 7.8 mainshock (01:17 UTC, 37.17N 37.08E). The Mw 7.5 Elbistan event followed at
10:24 UTC (38.11N 37.24E).

Parts:
  1. Weekly LR map sequence for East Anatolia (8 selected weeks, 2x4 panels) and an
     animated GIF with every week from 2023-01-16 to 2023-03-27.
  2. Model comparison (climatology, LR, GB, ETAS) for the mainshock and Elbistan cells,
     2022-10 .. 2023-07, log scale, with the observed M >= 4 weeks marked.
  3. "Was there a warning?": for every M >= 6 Gardner-Knopoff mainshock of the test
     period (2020-2026) the rank of its cell among all active cells in the forecast of
     the week it happened, for each model. The rank is computed with ties counted
     against the event (rank = number of cells with P >= P_cell), so it is exactly the
     smallest number of top-ranked cells that would have to be on alarm to catch it.
  4. Aftershock tracking: over the 12 weeks after the mainshock, the expected number of
     positive cell-weeks (sum of forecast probabilities) vs the observed number, in the
     cells hit by the two sequences (cells containing at least one event of the Mw 7.8
     or Mw 7.5 Gardner-Knopoff clusters with M >= Mc in that period).

Inputs:
  data/processed/pred_baselines.parquet, data/processed/pred_etas.parquet,
  data/processed/catalog_clean.parquet, data/processed/catalog_declustered.parquet
Outputs:
  results/figures/16_kahramanmaras_map_sequence.png
  results/figures/16_kahramanmaras_weekly.gif
  results/figures/16_kahramanmaras_models.png
  results/figures/16_kahramanmaras_aftershock_tracking.png
  results/kahramanmaras_extended.csv   (part 3: one row per event x model)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from config import (CELL_DEG, FEATURE_MC, FIGURES_DIR, PROCESSED_DIR, REGION, RESULTS_DIR,
                    TARGET_MAG, TEST_START)

MAINSHOCK = {"time": pd.Timestamp("2023-02-06 01:17"), "lat": 37.17, "lon": 37.08, "mag": 7.8}
SECOND = {"time": pd.Timestamp("2023-02-06 10:24"), "lat": 38.11, "lon": 37.24, "mag": 7.5}
EVENT_WEEK = pd.Timestamp("2023-02-06")
CELLS = {"Mainshock cell (2, 12): 37-38N, 37-38E": (2, 12),
         "Elbistan cell (3, 12): 38-39N, 37-38E": (3, 12)}

MODELS = {"Climatology": "p_climatology",
          "Logistic regression": "p_logistic_regression",
          "Gradient boosting": "p_gradient_boosting",
          "ETAS": "p_etas"}
COLORS = {"Climatology": "#666666", "Logistic regression": "#257de0",
          "Gradient boosting": "#f47230", "ETAS": "#b8262b"}
SHORT = {"Climatology": "clim", "Logistic regression": "lr", "Gradient boosting": "gb",
         "ETAS": "etas"}

MAP_BOX = {"lon_min": 32.0, "lon_max": 44.0, "lat_min": 35.0, "lat_max": 41.0}
MAP_WEEKS = ["2023-01-23", "2023-01-30", "2023-02-06", "2023-02-13",
             "2023-02-20", "2023-02-27", "2023-03-13", "2023-03-27"]
GIF_START, GIF_END = "2023-01-16", "2023-03-27"
TS_START, TS_END = "2022-10-01", "2023-07-01"
BIG_MAG = 6.0
# past-only features of the event cell at forecast time (from table.parquet)
CONTEXT = ["days_since_m4", "n30", "n365", "nbr_n30"]
TOP_K = (10, 14)          # alarm budgets for the summary (~7 % and ~10 % of 136 cells)
TRACK_WEEKS = 12          # weeks after the mainshock week used in part 4
PNORM = LogNorm(vmin=1e-3, vmax=1.0)

N_LON = int(round((REGION["lon_max"] - REGION["lon_min"]) / CELL_DEG))
N_LAT = int(round((REGION["lat_max"] - REGION["lat_min"]) / CELL_DEG))
LON_EDGES = REGION["lon_min"] + np.arange(N_LON + 1) * CELL_DEG
LAT_EDGES = REGION["lat_min"] + np.arange(N_LAT + 1) * CELL_DEG


def cell_id(i_lat, i_lon):
    return i_lat * N_LON + i_lon


def percent(x, _pos=None):
    if x >= 0.01:
        return f"{x:.0%}"
    return f"{x:.1%}"


def locate(ev: pd.DataFrame) -> pd.DataFrame:
    """Add cell indices and the forecast week (Monday 00:00 UTC) of each event."""
    ev = ev[ev.lat.between(REGION["lat_min"], REGION["lat_max"], inclusive="left")
            & ev.lon.between(REGION["lon_min"], REGION["lon_max"], inclusive="left")].copy()
    ev["i_lat"] = ((ev.lat - REGION["lat_min"]) // CELL_DEG).astype(int)
    ev["i_lon"] = ((ev.lon - REGION["lon_min"]) // CELL_DEG).astype(int)
    ev["cell"] = cell_id(ev.i_lat, ev.i_lon)
    day = ev.time.dt.normalize()
    ev["week"] = day - pd.to_timedelta(day.dt.day_of_week, unit="D")
    return ev


def load_predictions() -> pd.DataFrame:
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    etas = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet")
    pred = base.merge(etas[["week", "cell", "p_etas", "y"]], on=["week", "cell"],
                      suffixes=("", "_etas"), validate="one_to_one")
    assert (pred.y == pred.y_etas).all(), "targets of baseline and ETAS files differ"
    pred = pred.drop(columns="y_etas")
    pred["i_lat"] = pred.cell // N_LON
    pred["i_lon"] = pred.cell % N_LON
    pred["n_cells"] = pred.groupby("week").cell.transform("size")
    for col in MODELS.values():
        # ties counted against the cell: rank = number of cells with P >= P_cell
        pred["rank_" + col[2:]] = (pred.groupby("week")[col]
                                   .rank(ascending=False, method="max").astype(int))
    return pred


# ---------------------------------------------------------------- part 1: maps
def draw_map(ax, pred, events, week, mesh_only=False):
    d = pred[pred.week == week]
    grid = np.full((N_LAT, N_LON), np.nan)
    grid[d.i_lat, d.i_lon] = d.p_logistic_regression
    ax.add_patch(plt.Rectangle((MAP_BOX["lon_min"], MAP_BOX["lat_min"]),
                               MAP_BOX["lon_max"] - MAP_BOX["lon_min"],
                               MAP_BOX["lat_max"] - MAP_BOX["lat_min"], facecolor="white",
                               hatch="////", edgecolor="#c8c8c8", lw=0, zorder=0))
    mesh = ax.pcolormesh(LON_EDGES, LAT_EDGES, np.ma.masked_invalid(grid),
                         cmap=plt.get_cmap("Blues"), norm=PNORM, edgecolor="white",
                         linewidth=0.5)
    e = events[events.week == week]
    ax.scatter(e.lon, e.lat, s=5 + 4 * (e.mag - TARGET_MAG) ** 2, color="#f47230",
               edgecolor="#191919", linewidth=0.3, alpha=0.85, zorder=3)
    if week == EVENT_WEEK:
        for q, lab in ((MAINSHOCK, "Mw 7.8"), (SECOND, "Mw 7.5")):
            ax.scatter(q["lon"], q["lat"], marker="*", s=260, color="#f2a600",
                       edgecolor="#191919", linewidth=1, zorder=4)
            ax.annotate(lab, (q["lon"], q["lat"]), xytext=(9, -3),
                        textcoords="offset points", fontsize=8, fontweight="bold",
                        path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
    ax.set_xlim(MAP_BOX["lon_min"], MAP_BOX["lon_max"])
    ax.set_ylim(MAP_BOX["lat_min"], MAP_BOX["lat_max"])
    ax.set_aspect(1 / np.cos(np.deg2rad((MAP_BOX["lat_min"] + MAP_BOX["lat_max"]) / 2)))
    ax.set_xticks(np.arange(MAP_BOX["lon_min"], MAP_BOX["lon_max"] + 1, 2))
    ax.set_yticks(np.arange(MAP_BOX["lat_min"], MAP_BOX["lat_max"] + 1, 2))
    ax.tick_params(labelsize=8)
    r = d[d.cell == cell_id(*CELLS["Mainshock cell (2, 12): 37-38N, 37-38E"])].iloc[0]
    ax.set_title(f"Week of {week:%d %b %Y}\n{len(e)} M ≥ 4 events, mainshock cell "
                 f"P = {r.p_logistic_regression:.1%}", fontsize=9)
    return mesh


def map_legend_handles():
    return [Line2D([], [], ls="", marker="o", ms=5, color="#f47230", mec="#191919", mew=0.3,
                   label="M ≥ 4 event that week (size ~ magnitude)"),
            Line2D([], [], ls="", marker="*", ms=12, color="#f2a600", mec="#191919",
                   label="Mw 7.8 and Mw 7.5 (6 Feb 2023)"),
            plt.Rectangle((0, 0), 1, 1, fc="white", hatch="////", ec="#c8c8c8",
                          label="Inactive cell (no forecast)")]


def plot_map_sequence(pred, events, path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.4), layout="constrained")
    for ax, week in zip(axes.flat, pd.to_datetime(MAP_WEEKS)):
        mesh = draw_map(ax, pred, events, week)
    for ax in axes[:, 0]:
        ax.set_ylabel("Latitude (°N)")
    for ax in axes[-1]:
        ax.set_xlabel("Longitude (°E)")
    cbar = fig.colorbar(mesh, ax=axes, shrink=0.8, pad=0.01)
    cbar.set_label("Logistic regression P(M ≥ 4 in the week)")
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(percent))
    fig.legend(handles=map_legend_handles(), loc="outside lower center", ncol=3, fontsize=9,
               frameon=False)
    fig.suptitle("Kahramanmaras 2023: logistic regression forecasts issued each Monday "
                 "00:00 UTC (East Anatolia, 1° cells)", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_gif(pred, events, path):
    weeks = pd.date_range(GIF_START, GIF_END, freq="7D")
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    mesh = draw_map(ax, pred, events, weeks[0])
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.01)
    cbar.set_label("LR P(M ≥ 4 in the week)")
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(percent))
    fig.legend(handles=map_legend_handles(), loc="outside lower center", ncol=2, fontsize=7,
               frameon=False)

    def update(i):
        ax.clear()
        draw_map(ax, pred, events, weeks[i])
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")

    anim = FuncAnimation(fig, update, frames=len(weeks))
    anim.save(path, writer=PillowWriter(fps=1), dpi=100)
    plt.close(fig)


# ------------------------------------------------------- part 2: model comparison
def plot_models(pred, path):
    window = pred[(pred.week >= TS_START) & (pred.week < TS_END)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    for ax, (title, (il, io)) in zip(axes, CELLS.items()):
        d = window[(window.i_lat == il) & (window.i_lon == io)].sort_values("week")
        for name, col in MODELS.items():
            ls = "--" if name == "Climatology" else "-"
            ax.step(d.week, d[col], where="post", lw=1.8, ls=ls, color=COLORS[name],
                    label=name)
        pos = d[d.y == 1]
        ax.scatter(pos.week + pd.Timedelta(days=3.5), np.full(len(pos), 1.25), marker="v",
                   s=28, color="#191919", zorder=3, label="Week with M ≥ 4 in the cell")
        ax.axvline(MAINSHOCK["time"], color="#191919", lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.8)
        ax.yaxis.set_major_formatter(FuncFormatter(percent))
        ax.set_ylabel("P(M ≥ 4 in the week)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=0.3, which="major")
        week0 = d[d.week == EVENT_WEEK].iloc[0]
        txt = ", ".join(f"{SHORT[n].upper()} {week0[c]:.1%}" for n, c in MODELS.items())
        ax.text(0.01, 0.04, f"Forecast for week of 6 Feb (issued 1 h before): {txt}",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(fc="white", ec="#c8c8c8", alpha=0.9))
    axes[0].text(MAINSHOCK["time"] + pd.Timedelta(days=2), 2.5e-3, "6 Feb 2023\nMw 7.8 / 7.5",
                 fontsize=8)
    axes[0].legend(loc="upper left", fontsize=8, ncol=5, framealpha=0.95,
                   bbox_to_anchor=(0, 1.22))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Kahramanmaras 2023: four forecasting models in the two rupture cells",
                 fontsize=11, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------- part 3: alarm ranks
def big_mainshock_ranks(pred, decl, table) -> pd.DataFrame:
    test = pred[pred.period == "test"]
    feats = table.set_index(["week", "cell"])[CONTEXT]
    big = decl[decl.is_mainshock.fillna(False) & (decl.mag >= BIG_MAG)
               & (decl.time >= TEST_START)]
    big = locate(big).sort_values("time")
    rows = []
    for _, ev in big.iterrows():
        week = test[test.week == ev.week]
        if week.empty:
            continue
        r = week[week.cell == ev.cell]
        base = {"event_id": ev.event_id, "time": ev.time.strftime("%Y-%m-%d %H:%M"),
                "lat": ev.lat, "lon": ev.lon, "mag": ev.mag, "cell": ev.cell,
                "i_lat": ev.i_lat, "i_lon": ev.i_lon, "week": ev.week.date(),
                "n_cells": len(week), "n_positive_cells": int(week.y.sum()),
                "cell_active": not r.empty}
        if (ev.week, ev.cell) in feats.index:
            base.update(feats.loc[(ev.week, ev.cell)].to_dict())
        for name, col in MODELS.items():
            row = dict(base, model=name)
            if not r.empty:
                rank = int(r["rank_" + col[2:]].iloc[0])
                row.update(p=float(r[col].iloc[0]), rank=rank,
                           min_alarm_cells=rank, top_percent=100 * rank / len(week),
                           # random alarm: chance to catch the cell with `rank` alarms
                           p_random_catch=rank / len(week))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------- part 4: aftershock tracking
def aftershock_tracking(pred, decl):
    ids = decl.loc[decl.time.between(MAINSHOCK["time"] - pd.Timedelta(minutes=2),
                                     SECOND["time"] + pd.Timedelta(minutes=2))
                   & (decl.mag >= 7.4), "event_id"].tolist()
    assert len(ids) == 2, ids
    end = EVENT_WEEK + pd.Timedelta(weeks=TRACK_WEEKS + 1)
    seq = decl[decl.cluster_mainshock.isin(ids) & (decl.time >= MAINSHOCK["time"])
               & (decl.time < end) & (decl.mag >= FEATURE_MC)]
    seq = locate(seq)
    cells = sorted(set(seq.cell) & set(pred.cell))
    d = pred[pred.cell.isin(cells) & (pred.week >= EVENT_WEEK) & (pred.week < end)]
    agg = {"observed": ("y", "sum"), "n_cells": ("cell", "size")}
    for name, col in MODELS.items():
        agg["exp_" + SHORT[name]] = (col, "sum")
        d = d.assign(**{"var_" + SHORT[name]: d[col] * (1 - d[col])})
        agg["var_" + SHORT[name]] = ("var_" + SHORT[name], "sum")
    weekly = d.groupby("week").agg(**agg).reset_index()
    weekly["week_no"] = ((weekly.week - EVENT_WEEK).dt.days // 7).astype(int)
    return weekly, cells, seq


def plot_tracking(weekly, n_cells, path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4.8),
                                  gridspec_kw={"width_ratios": [1.6, 1]})
    x = weekly.week_no.to_numpy()
    ax.bar(x, weekly.observed, width=0.75, color="#d4d4d4", edgecolor="#9c9c9c",
           label="Observed positive cell-weeks")
    for name in MODELS:
        s = SHORT[name]
        ls = "--" if name == "Climatology" else "-"
        ax.plot(x, weekly["exp_" + s], ls=ls, marker="o", ms=4, lw=1.8, color=COLORS[name],
                label=f"{name} expected")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}\n{d:%d %b}" for w, d in zip(x, weekly.week)], fontsize=8)
    ax.set_xlabel("Week after the mainshock week (0 = week of 6 Feb, forecast issued "
                  "before the Mw 7.8)")
    ax.set_ylabel(f"Cell-weeks with M ≥ 4 (of {n_cells} cells)")
    ax.set_ylim(0, n_cells + 1)
    ax.set_title("Weekly: expected (sum of P) vs observed", loc="left", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="upper right")

    after = weekly[weekly.week_no >= 1]
    xa = after.week_no.to_numpy()
    ax2.plot(xa, after.observed.cumsum(), color="#191919", lw=2.2, marker="s", ms=4,
             label="Observed")
    for name in MODELS:
        s = SHORT[name]
        cum = after["exp_" + s].cumsum()
        sd = np.sqrt(after["var_" + s].cumsum())
        ls = "--" if name == "Climatology" else "-"
        ax2.plot(xa, cum, ls=ls, lw=1.8, color=COLORS[name], label=name)
        if name != "Climatology":
            ax2.fill_between(xa, cum - 2 * sd, cum + 2 * sd, color=COLORS[name], alpha=0.12,
                             lw=0)
    ax2.set_xticks(xa)
    ax2.set_xlabel("Week after the mainshock week")
    ax2.set_ylabel("Cumulative cell-weeks with M ≥ 4")
    ax2.set_title("Cumulative, weeks 1-12 (band: ±2 sd, Poisson-binomial)", loc="left",
                  fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Kahramanmaras 2023 aftershock tracking: {n_cells} cells hit by the Mw 7.8 "
                 f"and Mw 7.5 sequences", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    pred = load_predictions()
    catalog = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    decl = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    events = locate(catalog[catalog.mag >= TARGET_MAG])

    # consistency check against 08_case_study.py
    old = pd.read_csv(RESULTS_DIR / "kahramanmaras_weeks.csv", parse_dates=["week"])
    chk = old.merge(pred, on=["week", "cell"], suffixes=("_old", ""))
    diff = (chk.p_logistic_regression_old - chk.p_logistic_regression).abs().max()
    print(f"Check vs kahramanmaras_weeks.csv: {len(chk)} rows, max |dP_LR| = {diff:.2e}, "
          f"y equal: {(chk.y_old == chk.y).all()}")

    # part 1
    plot_map_sequence(pred, events, FIGURES_DIR / "16_kahramanmaras_map_sequence.png")
    make_gif(pred, events, FIGURES_DIR / "16_kahramanmaras_weekly.gif")
    # part 2
    plot_models(pred, FIGURES_DIR / "16_kahramanmaras_models.png")

    # part 3
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    ranks = big_mainshock_ranks(pred, decl, table)
    ranks.to_csv(RESULTS_DIR / "kahramanmaras_extended.csv", index=False, float_format="%.6f")
    wide = ranks.pivot_table(index=["time", "mag", "i_lat", "i_lon", "n_positive_cells"],
                             columns="model", values="rank", sort=False)[list(MODELS)]
    print(f"\nM >= {BIG_MAG} mainshocks in the test period: rank of the event cell in the "
          f"forecast of its week (= smallest number of alarm cells that catches it), "
          f"of {pred.groupby('week').size().iloc[0]} cells")
    print(wide.to_string())
    print("\nMedian rank per model:", wide.median().round(1).to_dict())
    ctx = ranks.drop_duplicates("event_id").set_index(["time", "mag"])[CONTEXT]
    print("\nPast-only features of the event cell at forecast time:")
    print(ctx.to_string())
    test = pred[pred.period == "test"]
    pos = test[test.y == 1]
    for k in TOP_K:
        hits = {n: int((wide[n] <= k).sum()) for n in MODELS}
        ref = {n: f"{(pos['rank_' + c[2:]] <= k).mean():.0%}" for n, c in MODELS.items()}
        print(f"Caught with top-{k} alarms: {hits} of {len(wide)} M >= {BIG_MAG} "
              f"mainshocks; all positive test cell-weeks: {ref}")
    week0 = ranks[ranks.week == EVENT_WEEK.date()]
    print("\nWeek of 2023-02-06 (forecast issued ~1 h before the Mw 7.8):")
    print(week0[["time", "mag", "model", "p", "rank", "top_percent"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # part 4
    weekly, cells, seq = aftershock_tracking(pred, decl)
    plot_tracking(weekly, len(cells),
                  FIGURES_DIR / "16_kahramanmaras_aftershock_tracking.png")
    print(f"\nAftershock tracking: {len(seq)} cluster events (M >= {FEATURE_MC}) in "
          f"{len(cells)} active cells: {cells}")
    cols = ["week", "week_no", "observed"] + ["exp_" + SHORT[n] for n in MODELS]
    print(weekly[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    for label, sub in (("week 0 (issued before the mainshock)", weekly[weekly.week_no == 0]),
                       (f"weeks 1-{TRACK_WEEKS}", weekly[weekly.week_no >= 1])):
        parts = [f"observed {int(sub.observed.sum())}"]
        for n in MODELS:
            s = SHORT[n]
            parts.append(f"{s} {sub['exp_' + s].sum():.1f} "
                         f"(±{2 * np.sqrt(sub['var_' + s].sum()):.1f})")
        print(f"  {label}: " + ", ".join(parts))


if __name__ == "__main__":
    main()
