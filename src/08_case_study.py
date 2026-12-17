"""Step 8: Case study of the 6 February 2023 Kahramanmaras earthquakes.

Uses the frozen test-period forecasts from 07_final_test.py (no model is refit).
2023-02-06 is a Monday, so the forecast for that week was issued at 00:00 UTC,
about 1 hour before the Mw 7.8 mainshock (01:17 UTC). It therefore shows what the
models "knew" just before the sequence started.

Cells studied (1° x 1°, i_lat = floor(lat - 35), i_lon = floor(lon - 25)):
  Mainshock cell (2, 12): Mw 7.8, 2023-02-06 01:17 UTC, 37.17N 37.08E
  Elbistan cell  (3, 12): Mw 7.5, 2023-02-06 10:24 UTC, 38.11N 37.24E

Inputs:
  data/processed/test_predictions.parquet
  data/processed/catalog_clean.parquet

Outputs:
  results/figures/09_kahramanmaras_timeseries.png
  results/figures/09_kahramanmaras_maps.png
  results/kahramanmaras_weeks.csv
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, ScalarFormatter

from config import (CELL_DEG, FIGURES_DIR, HORIZON_DAYS, PROCESSED_DIR, REGION,
                    RESULTS_DIR, TARGET_MAG)

MAINSHOCK = {"time": pd.Timestamp("2023-02-06 01:17"), "lat": 37.17, "lon": 37.08, "mag": 7.8}
SECOND = {"time": pd.Timestamp("2023-02-06 10:24"), "lat": 38.11, "lon": 37.24, "mag": 7.5}
EVENT_WEEK = pd.Timestamp("2023-02-06")
CELLS = {"Mainshock cell (2, 12)": (2, 12), "Elbistan cell (3, 12)": (3, 12)}

MODELS = {"Climatology": "p_climatology",
          "Logistic regression": "p_logistic_regression",
          "Gradient boosting": "p_gradient_boosting"}
COLORS = {"Climatology": "#666666", "Logistic regression": "#257de0",
          "Gradient boosting": "#f47230"}

TS_START, TS_END = "2022-10-01", "2023-07-01"       # time-series window
CSV_START, CSV_END = "2023-01-02", "2023-03-27"     # table window (inclusive)
MAP_WEEKS = ["2023-01-30", "2023-02-06", "2023-02-13"]
MAP_BOX = {"lon_min": 32.0, "lon_max": 44.0, "lat_min": 35.0, "lat_max": 41.0}

N_LON = int(round((REGION["lon_max"] - REGION["lon_min"]) / CELL_DEG))
N_LAT = int(round((REGION["lat_max"] - REGION["lat_min"]) / CELL_DEG))


def cell_id(i_lat, i_lon):
    return i_lat * N_LON + i_lon


def target_events(catalog: pd.DataFrame) -> pd.DataFrame:
    """M >= TARGET_MAG events inside the region, with their cell and forecast week
    (the Monday 00:00 UTC that starts the week containing the event)."""
    ev = catalog[(catalog.mag >= TARGET_MAG)
                 & catalog.lat.between(REGION["lat_min"], REGION["lat_max"], inclusive="left")
                 & catalog.lon.between(REGION["lon_min"], REGION["lon_max"], inclusive="left")].copy()
    ev["i_lat"] = ((ev.lat - REGION["lat_min"]) // CELL_DEG).astype(int).clip(0, N_LAT - 1)
    ev["i_lon"] = ((ev.lon - REGION["lon_min"]) // CELL_DEG).astype(int).clip(0, N_LON - 1)
    ev["cell"] = cell_id(ev.i_lat, ev.i_lon)
    day = ev.time.dt.normalize()
    ev["week"] = day - pd.to_timedelta(day.dt.day_of_week, unit="D")
    return ev


def add_counts(pred: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Number of M >= TARGET_MAG events in [week, week + 7 days) for every row."""
    assert HORIZON_DAYS == 7, "weekly counting assumes a 7-day horizon"
    counts = events.groupby(["week", "cell"]).size().rename("n_m4")
    out = pred.merge(counts, left_on=["week", "cell"], right_index=True, how="left")
    out["n_m4"] = out.n_m4.fillna(0).astype(int)
    return out


def add_ranks(pred: pd.DataFrame) -> pd.DataFrame:
    """Rank of each cell's forecast among all active cells in the same week (1 = highest)."""
    pred = pred.copy()
    for name, col in MODELS.items():
        if name == "Climatology":
            continue
        rank_col = "rank_" + col[2:]
        pred[rank_col] = pred.groupby("week")[col].rank(ascending=False, method="min").astype(int)
    pred["n_cells"] = pred.groupby("week").cell.transform("size")
    return pred


def percent(x, _pos=None):
    if x >= 0.01:
        return f"{x:.0%}"
    return f"{x:.1%}"


def plot_timeseries(pred: pd.DataFrame, path):
    window = pred[(pred.week >= TS_START) & (pred.week < TS_END)]
    fig, axes = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.3, 3, 1.3]})
    for k, (title, (il, io)) in enumerate(CELLS.items()):
        ax_p, ax_n = axes[2 * k], axes[2 * k + 1]
        d = window[(window.i_lat == il) & (window.i_lon == io)].sort_values("week")
        for name, col in MODELS.items():
            ax_p.plot(d.week, d[col], "-", lw=2, color=COLORS[name], label=name,
                      marker="o", ms=3)
        ax_p.set_yscale("log")
        ax_p.set_ylim(1e-3, 1.5)
        ax_p.yaxis.set_major_formatter(FuncFormatter(percent))
        ax_p.set_ylabel("P(M ≥ 4 in week)")
        ax_p.set_title(title, loc="left", fontsize=11)
        ax_p.grid(alpha=0.3, which="major")

        ax_n.bar(d.week, d.n_m4, width=5, color="#9c9c9c", align="edge")
        ax_n.set_yscale("symlog", linthresh=1)
        ax_n.set_ylim(0, max(10, d.n_m4.max() * 2))
        ax_n.yaxis.set_major_formatter(ScalarFormatter())
        ax_n.set_ylabel("Observed\nM ≥ 4 count")
        ax_n.grid(alpha=0.3, axis="y")
        peak = d.loc[d.n_m4.idxmax()]
        ax_n.annotate(f"{peak.n_m4}", (peak.week + pd.Timedelta(days=2.5), peak.n_m4),
                      xytext=(4, -2), textcoords="offset points", fontsize=8, va="top")

        for ax in (ax_p, ax_n):
            ax.axvline(MAINSHOCK["time"], color="#191919", lw=1, ls="--")
    axes[0].text(MAINSHOCK["time"], 1.5, "  6 Feb 2023 Mw 7.8 / 7.5", va="top", fontsize=8)
    axes[0].legend(loc="lower right", fontsize=8, ncol=3, framealpha=0.9)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Kahramanmaras 2023: weekly forecasts issued each Monday 00:00 UTC "
                 "(test period, frozen models)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_maps(pred: pd.DataFrame, events: pd.DataFrame, path):
    norm = LogNorm(vmin=1e-3, vmax=1.0)
    cmap = plt.get_cmap("Blues").copy()
    lon_edges = REGION["lon_min"] + np.arange(N_LON + 1) * CELL_DEG
    lat_edges = REGION["lat_min"] + np.arange(N_LAT + 1) * CELL_DEG
    aspect = 1 / np.cos(np.deg2rad((MAP_BOX["lat_min"] + MAP_BOX["lat_max"]) / 2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    for ax, week in zip(axes, pd.to_datetime(MAP_WEEKS)):
        d = pred[pred.week == week]
        grid = np.full((N_LAT, N_LON), np.nan)     # inactive cells stay blank
        grid[d.i_lat, d.i_lon] = d.p_logistic_regression
        mesh = ax.pcolormesh(lon_edges, lat_edges, np.ma.masked_invalid(grid), cmap=cmap,
                             norm=norm, edgecolor="white", linewidth=0.5)
        # outline of the cells that had a positive target (y = 1) this week
        for _, r in d[d.y == 1].iterrows():
            ax.add_patch(plt.Rectangle((lon_edges[r.i_lon], lat_edges[r.i_lat]), CELL_DEG,
                                       CELL_DEG, fill=False, edgecolor="#191919", lw=1.2))
        e = events[events.week == week]
        ax.scatter(e.lon, e.lat, s=6 + 4 * (e.mag - TARGET_MAG) ** 2, color="#f47230",
                   edgecolor="#191919", linewidth=0.3, alpha=0.8, zorder=3)
        if week == EVENT_WEEK:
            for q, lab in ((MAINSHOCK, "Mw 7.8"), (SECOND, "Mw 7.5")):
                ax.scatter(q["lon"], q["lat"], marker="*", s=320, color="#f2a600",
                           edgecolor="#191919", linewidth=1, zorder=4)
                ax.annotate(lab, (q["lon"], q["lat"]), xytext=(10, -3),
                            textcoords="offset points", fontsize=9, fontweight="bold",
                            path_effects=[patheffects.withStroke(linewidth=3,
                                                                 foreground="white")])
        ax.set_xlim(MAP_BOX["lon_min"], MAP_BOX["lon_max"])
        ax.set_ylim(MAP_BOX["lat_min"], MAP_BOX["lat_max"])
        ax.set_aspect(aspect)
        ax.set_xticks(np.arange(MAP_BOX["lon_min"], MAP_BOX["lon_max"] + 1, 2))
        ax.set_yticks(np.arange(MAP_BOX["lat_min"], MAP_BOX["lat_max"] + 1, 1))
        ax.set_xlabel("Longitude (°E)")
        # hatched background shows through the masked (inactive) cells
        ax.add_patch(plt.Rectangle((MAP_BOX["lon_min"], MAP_BOX["lat_min"]),
                                   MAP_BOX["lon_max"] - MAP_BOX["lon_min"],
                                   MAP_BOX["lat_max"] - MAP_BOX["lat_min"], facecolor="white",
                                   hatch="////", edgecolor="#c8c8c8", lw=0, zorder=0))
        main = d[(d.i_lat == CELLS["Mainshock cell (2, 12)"][0])
                 & (d.i_lon == CELLS["Mainshock cell (2, 12)"][1])]
        p_main = main.p_logistic_regression.iloc[0]
        ax.set_title(f"Week of {week:%d %b %Y}: {len(e)} M ≥ 4 events in region\n"
                     f"mainshock cell P = {p_main:.1%}", fontsize=10)
    axes[0].set_ylabel("Latitude (°N)")
    handles = [Line2D([], [], ls="", marker="o", ms=5, color="#f47230", mec="#191919",
                      mew=0.3, label="M ≥ 4 event in that week (size ~ magnitude)"),
               Line2D([], [], ls="", marker="*", ms=13, color="#f2a600", mec="#191919",
                      label="Mw 7.8 and Mw 7.5 mainshocks"),
               plt.Rectangle((0, 0), 1, 1, fill=False, ec="#191919", lw=1.2,
                             label="Cell with y = 1 (had an M ≥ 4 event)"),
               plt.Rectangle((0, 0), 1, 1, fc="white", hatch="////", ec="#c8c8c8",
                             label="Inactive cell (no forecast)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    cbar = fig.colorbar(mesh, ax=axes, shrink=0.9, pad=0.015)
    cbar.set_label("Logistic regression P(M ≥ 4 in week)")
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(percent))
    fig.suptitle("Logistic regression weekly forecasts around the 6 Feb 2023 "
                 "Kahramanmaras earthquakes", fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    pred = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    catalog = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    events = target_events(catalog)
    pred = add_ranks(add_counts(pred, events))

    # consistency check: y must equal (count > 0)
    mismatch = pred[(pred.n_m4 > 0).astype(int) != pred.y]
    print(f"Rows where y != (count > 0): {len(mismatch)} of {len(pred):,}")

    plot_timeseries(pred, FIGURES_DIR / "09_kahramanmaras_timeseries.png")
    plot_maps(pred, events, FIGURES_DIR / "09_kahramanmaras_maps.png")

    ids = [cell_id(il, io) for il, io in CELLS.values()]
    table = pred[pred.cell.isin(ids) & (pred.week >= CSV_START) & (pred.week <= CSV_END)]
    cols = (["week", "cell", "i_lat", "i_lon"] + list(MODELS.values())
            + ["y", "n_m4", "rank_logistic_regression", "rank_gradient_boosting", "n_cells"])
    table = table[cols].sort_values(["cell", "week"]).reset_index(drop=True)
    table.to_csv(RESULTS_DIR / "kahramanmaras_weeks.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nWeek of {EVENT_WEEK.date()} (forecast issued ~1 h before the mainshock):")
    week = pred[pred.week == EVENT_WEEK]
    for title, (il, io) in CELLS.items():
        r = week[week.cell == cell_id(il, io)].iloc[0]
        for name in ("Logistic regression", "Gradient boosting"):
            col = MODELS[name]
            rank = int(r["rank_" + col[2:]])
            n = int(r.n_cells)
            print(f"  {title}, {name}: P = {r[col]:.4f}, rank {rank} of {n} cells "
                  f"(top {100 * rank / n:.0f}%); climatology P = {r.p_climatology:.4f}")


if __name__ == "__main__":
    main()
