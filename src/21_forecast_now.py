"""Step 21: Prospective (forward-in-time) forecast for one future week, and its scoring.

Everything in steps 3-20 is retrospective. This script issues a real forecast for a
week that has not started yet; the forecast files are committed to the public
repository BEFORE the week starts (the commit timestamp proves it) and scored after
the week has ended. Protocol: forecasts/README.md.

In two sentences: on Sunday we download the newest EMSC events, compute the same 12
features as in table.parquet for the coming Monday, refit the three frozen models
(climatology, logistic regression, gradient boosting) on every past week whose outcome
is already known, and save the probabilities per cell. After the week we download its
events, see which cells had an M >= 4 event and compute Brier score, BSS and
log-likelihood of the forecast.

Subcommands (run from src/):
  forecast --week YYYY-MM-DD [--retrospective] [--offline] [--out-dir DIR]
      YYYY-MM-DD must be a Monday (week start t, 00:00 UTC). Refuses if the week has
      already started unless --retrospective is given; a retrospective forecast uses
      only events before t and is labelled prospective: false.
      --offline (only with --retrospective): no download, use catalog_live.parquet if it
      exists, else catalog_clean.parquet.
  evaluate --week YYYY-MM-DD [--out-dir DIR]
      Needs forecasts/forecast_YYYY-MM-DD.csv. Refuses while t + 7 days + 1 day (catalog
      latency margin) is in the future.

Feature consistency: the features come from the unchanged build_table function of
03_build_table.py, called with its `end` argument set to t + 7 days (so that week t
exists in the table); every feature of week t only uses
events before t, so the end date does not change any feature value. The tests in
test_forecast_now.py check that this reproduces table.parquet exactly.

Inputs:
  data/processed/catalog_clean.parquet, data/processed/table.parquet,
  results/selected_params.json, EMSC FDSN web service
Outputs (default directories; all go to --out-dir if given):
  data/processed/catalog_live.parquet          catalog_clean + newly downloaded events
  forecasts/forecast_YYYY-MM-DD.csv / .json    probabilities per cell + metadata
  results/figures/22_forecast_YYYY-MM-DD.png   map of the logistic regression forecast
  forecasts/evaluation_YYYY-MM-DD.csv          scores per model
  forecasts/evaluation_YYYY-MM-DD_cells.csv    positive cells with probability and rank
  forecasts/evaluation_YYYY-MM-DD_events.csv   observed M >= 4 events of the week
  results/figures/22_evaluation_YYYY-MM-DD.png forecast map with observed epicentres
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (CELL_DEG, FIGURES_DIR, HISTORY_START, HORIZON_DAYS, PROCESSED_DIR,
                    REGION, RESULTS_DIR, ROOT, TARGET_MAG, TRAIN_START)
from evaluation import FEATURES, brier, fit_climatology, predict_climatology
from magnitude_scaling import scale_probability
from models import gradient_boosting, logistic_regression, predict


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


download_mod = load_script("download_data_fc", "01_download_data.py")
build_table_mod = load_script("build_table_fc", "03_build_table.py")

FORECAST_DIR = ROOT / "forecasts"
LIVE_CATALOG = PROCESSED_DIR / "catalog_live.parquet"
BIN = 0.1                        # magnitude rounding, as in 02_clean_eda.clean
DOWNLOAD_OVERLAP_DAYS = 30       # re-download the last 30 days of catalog_clean
DOWNLOAD_CHUNK_DAYS = 60         # well below the 20000-event request limit
LATENCY_MARGIN_DAYS = 1          # evaluate only 1 day after the week has ended
PRIMARY_MODEL = "Logistic regression"
MODEL_KEYS = {"Climatology": "p_climatology", "Logistic regression": "p_logistic_regression",
              "Gradient boosting": "p_gradient_boosting"}
BUILDERS = {"Logistic regression": logistic_regression, "Gradient boosting": gradient_boosting}
N_TOP = 10
# Secondary, indicative output: P(M >= 5) by Gutenberg-Richter scaling of P(M >= 4).
# b = 1.0 is the only value with which every model passes the validation (2016-2019)
# N-test for M >= 5; see 26_large_magnitude.py and results/large_magnitude_b_value.csv.
B_VALUE_M5 = 1.0
M5 = 5.0


# ----------------------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------------------
def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The cleaning rules of 02_clean_eda.clean applied to a DataFrame instead of a file:
    UTC time without time zone, drop missing values, region filter, magnitude rounded to
    0.1, dedupe by event_id, sort by time."""
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601").dt.tz_localize(None)
    df = df.dropna(subset=["time", "lat", "lon", "mag"])
    df = df[(df.lat >= REGION["lat_min"]) & (df.lat < REGION["lat_max"])
            & (df.lon >= REGION["lon_min"]) & (df.lon < REGION["lon_max"])]
    df["mag"] = (df["mag"] / BIN).round() * BIN
    return df.drop_duplicates("event_id").sort_values("time").reset_index(drop=True)


def download_events(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """EMSC events in [start, end), cleaned, downloaded in chunks."""
    bounds = list(pd.date_range(start, end, freq=f"{DOWNLOAD_CHUNK_DAYS}D")) + [end]
    bounds = sorted(set(bounds))
    chunks = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        df = download_mod.download_chunk("emsc", a.strftime("%Y-%m-%dT%H:%M:%S"),
                                         b.strftime("%Y-%m-%dT%H:%M:%S"))
        if len(df) >= download_mod.MAX_EVENTS:
            raise RuntimeError(f"download {a} - {b} hit the request limit")
        print(f"  EMSC {a} -> {b}: {len(df)} events", flush=True)
        chunks.append(df)
        time.sleep(1)
    chunks = [c for c in chunks if len(c)]
    if not chunks:
        return pd.DataFrame(columns=["event_id", "time", "lat", "lon", "depth", "mag",
                                     "mag_type"])
    df = clean_frame(pd.concat(chunks, ignore_index=True))
    return df[(df.time >= start) & (df.time < end)].reset_index(drop=True)


def merge_catalogs(base: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """base + new, deduped by event_id. An event already in base keeps its base version,
    so that the history the models were evaluated on does not change."""
    new = new.astype({"event_id": base["event_id"].dtype})
    cat = pd.concat([base, new[base.columns]], ignore_index=True)
    cat["time"] = cat["time"].astype("datetime64[us]")
    return cat.drop_duplicates("event_id", keep="first").sort_values(
        "time", kind="stable").reset_index(drop=True)


def update_live_catalog(now: pd.Timestamp, path: Path = LIVE_CATALOG) -> pd.DataFrame:
    """Download from 30 days before the last catalog_clean event up to now, merge with
    catalog_clean and save. catalog_clean.parquet and data/raw are never written."""
    base = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    start = (base.time.max() - pd.Timedelta(days=DOWNLOAD_OVERLAP_DAYS)).floor("D")
    print(f"Downloading EMSC events {start} -> {now} ...")
    new = download_events(start, now)
    cat = merge_catalogs(base, new)
    path.parent.mkdir(parents=True, exist_ok=True)
    cat.to_parquet(path)
    print(f"  {len(new)} downloaded, {len(cat) - len(base)} new -> {path} ({len(cat)} events)")
    return cat


# ----------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------
def build_table_until(catalog: pd.DataFrame, end: pd.Timestamp, active_cells) -> pd.DataFrame:
    """03_build_table.build_table with the table end date moved to `end` (exclusive).
    The last week in the result is the last Monday t with t + 7 days <= end."""
    return build_table_mod.build_table(catalog, active_cells=active_cells, end=pd.Timestamp(end))


def live_table_for(catalog: pd.DataFrame, week: pd.Timestamp, active_cells,
                   cutoff: pd.Timestamp = None) -> pd.DataFrame:
    """Cell x week table up to and including week start `week`, built only from events
    before min(cutoff, week). Rows of earlier weeks have a y only if their window ended
    before that limit (see training_rows)."""
    week = pd.Timestamp(week)
    limit = week if cutoff is None else min(pd.Timestamp(cutoff), week)
    known = catalog[catalog.time < limit]
    return build_table_until(known, week + pd.Timedelta(days=HORIZON_DAYS), active_cells)


def week_rows(live_table: pd.DataFrame, week: pd.Timestamp) -> pd.DataFrame:
    """Feature rows (one per active cell) of week start `week`. The y column is dropped:
    it is not known at forecast time."""
    rows = live_table[live_table.week == pd.Timestamp(week)].drop(columns="y")
    return rows.sort_values("cell").reset_index(drop=True)


def features_for_week(catalog, week, active_cells, cutoff=None) -> pd.DataFrame:
    """The feature rows the forecast uses for week start `week`."""
    return week_rows(live_table_for(catalog, week, active_cells, cutoff), week)


def training_rows(table: pd.DataFrame, live_table: pd.DataFrame,
                  cutoff: pd.Timestamp) -> pd.DataFrame:
    """Every row with week >= TRAIN_START whose whole target window ends at or before the
    data cutoff: rows of table.parquet first, then rows built from catalog_live for weeks
    after the end of table.parquet."""
    horizon = pd.Timedelta(days=HORIZON_DAYS)
    old = table[(table.week >= TRAIN_START) & (table.week + horizon <= cutoff)]
    new = live_table[(live_table.week > table.week.max())
                     & (live_table.week + horizon <= cutoff)]
    return pd.concat([old, new[table.columns]], ignore_index=True)


# ----------------------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------------------
def cell_grid(cells: pd.Series, values: pd.Series) -> np.ndarray:
    n_lat, n_lon = build_table_mod.grid_shape()
    grid = np.full((n_lat, n_lon), np.nan)
    grid[cells.to_numpy() // n_lon, cells.to_numpy() % n_lon] = values.to_numpy()
    return grid


def draw_forecast_map(fc: pd.DataFrame, title: str, path: Path, events: pd.DataFrame = None):
    """Logistic regression probability per active cell; the top-10 cells are numbered.
    events (optional): observed M >= TARGET_MAG epicentres to overlay."""
    lon_edges = np.arange(REGION["lon_min"], REGION["lon_max"] + CELL_DEG / 2, CELL_DEG)
    lat_edges = np.arange(REGION["lat_min"], REGION["lat_max"] + CELL_DEG / 2, CELL_DEG)
    grid = cell_grid(fc.cell, fc.p_logistic_regression)
    fig, ax = plt.subplots(figsize=(12, 5.8))
    mesh = ax.pcolormesh(lon_edges, lat_edges, np.ma.masked_invalid(grid), cmap="YlOrRd",
                         vmin=0, vmax=max(0.05, float(np.nanmax(grid))), edgecolors="0.85",
                         linewidth=0.3)
    fig.colorbar(mesh, ax=ax, shrink=0.85,
                 label=f"P(at least one M >= {TARGET_MAG:.1f} in the week), logistic regression")
    top = fc.nlargest(N_TOP, "p_logistic_regression")
    for rank, (_, r) in enumerate(top.iterrows(), start=1):
        ax.add_patch(plt.Rectangle((r.lon_center - CELL_DEG / 2, r.lat_center - CELL_DEG / 2),
                                   CELL_DEG, CELL_DEG, fill=False, ec="k", lw=1.6))
        ax.text(r.lon_center, r.lat_center, str(rank), ha="center", va="center", fontsize=9,
                fontweight="bold")
    if events is not None and len(events):
        ax.scatter(events.lon, events.lat, s=80 * (events.mag - TARGET_MAG + 1) ** 2,
                   marker="*", c="tab:blue", edgecolors="k", lw=0.8, zorder=5,
                   label=f"Observed M >= {TARGET_MAG:.1f} epicentres ({len(events)} events)")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), frameon=False)
    ax.text(1.0, -0.1, "White: inactive cell (not forecast)", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="0.3")
    ax.add_patch(plt.Rectangle((REGION["lon_min"], REGION["lat_min"]),
                               REGION["lon_max"] - REGION["lon_min"],
                               REGION["lat_max"] - REGION["lat_min"], fill=False, ec="k", lw=1))
    ax.set_xlim(REGION["lon_min"] - 0.2, REGION["lon_max"] + 0.2)
    ax.set_ylim(REGION["lat_min"] - 0.2, REGION["lat_max"] + 0.2)
    ax.set_aspect(1 / np.cos(np.radians(39)))
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------------
def parse_week(text: str) -> pd.Timestamp:
    week = pd.Timestamp(text)
    if week != week.normalize() or week.day_of_week != 0:
        raise SystemExit(f"--week must be a Monday (YYYY-MM-DD), got {text}")
    return week


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")


def output_dirs(out_dir):
    if out_dir is None:
        return FORECAST_DIR, FIGURES_DIR
    return Path(out_dir), Path(out_dir)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cmd_forecast(week: pd.Timestamp, retrospective: bool, offline: bool, out_dir) -> dict:
    started = time.time()
    now = utc_now()
    if now >= week and not retrospective:
        raise SystemExit(f"The week {week.date()} has already started ({now} UTC). "
                         "Use --retrospective for a forecast that only uses events before t.")
    if offline and not retrospective:
        raise SystemExit("--offline is only allowed with --retrospective")
    if offline:
        path = LIVE_CATALOG if LIVE_CATALOG.exists() else PROCESSED_DIR / "catalog_clean.parquet"
        catalog = pd.read_parquet(path)
        print(f"Offline: using {path} ({len(catalog)} events)")
    else:
        catalog = update_live_catalog(now)
    prospective = now < week
    # Prospective: everything downloaded until now. Retrospective: only events before t.
    cutoff = now if prospective else week
    known = catalog[catalog.time < cutoff]

    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    active = sorted(table.cell.unique())
    live_table = live_table_for(catalog, week, active, cutoff)
    rows = week_rows(live_table, week)
    assert len(rows) == len(active), "every active cell needs a feature row"
    fit_rows = training_rows(table, live_table, cutoff)

    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)
    out = rows[["cell", "lat_center", "lon_center"]].copy()
    out["p_climatology"] = predict_climatology(fit_climatology(fit_rows), rows)
    for name, builder in BUILDERS.items():
        model = builder(**params[name]).fit(fit_rows[FEATURES], fit_rows.y)
        out[MODEL_KEYS[name]] = predict(model, rows)
    out["rank_logistic_regression"] = out.p_logistic_regression.rank(
        ascending=False, method="min").astype(int)
    for key in MODEL_KEYS.values():
        out[key.replace("p_", "p5_", 1)] = scale_probability(out[key], B_VALUE_M5, M5)
    out = pd.concat([out, rows[FEATURES]], axis=1)

    fc_dir, fig_dir = output_dirs(out_dir)
    fc_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = week.strftime("%Y-%m-%d")
    out.to_csv(fc_dir / f"forecast_{tag}.csv", index=False, float_format="%.6g")

    used = known[known.time >= pd.Timestamp(HISTORY_START)]
    top = out.nsmallest(N_TOP, "rank_logistic_regression")
    meta = {
        "week_start_utc": str(week),
        "week_end_utc": str(week + pd.Timedelta(days=HORIZON_DAYS)),
        "target": f"at least one M >= {TARGET_MAG} event (EMSC) in the 1x1 degree cell "
                  "during [week_start, week_end)",
        "prospective": bool(prospective),
        "issue_time_utc": str(now),
        "data_cutoff_utc": str(cutoff),
        # Hours between the data cutoff and t: the last part of the 7-day feature window
        # has no data yet (keep it small by issuing late on Sunday).
        "hours_without_data_before_t": round((week - cutoff) / pd.Timedelta(hours=1), 2),
        "last_event_time_utc": str(known.time.max()),
        "n_events_used": int(len(used)),
        "catalog_source": "offline file" if offline else "catalog_clean + EMSC download",
        "n_cells": int(len(out)),
        "n_training_rows": int(len(fit_rows)),
        "training_weeks": [str(fit_rows.week.min().date()), str(fit_rows.week.max().date())],
        "primary_model": PRIMARY_MODEL,
        "hyperparameters": params,
        "expected_positive_cells": {name: round(float(out[key].sum()), 3)
                                    for name, key in MODEL_KEYS.items()},
        "expected_positive_cells_m5": {name: round(float(out[key.replace("p_", "p5_", 1)].sum()), 3)
                                       for name, key in MODEL_KEYS.items()},
        "p5_note": (f"P(M >= {M5}) = Gutenberg-Richter scaling of P(M >= {TARGET_MAG}) with "
                    f"b = {B_VALUE_M5}; indicative only and not scored: in 2020-2026 the "
                    "number of M >= 5 cell-weeks was 1.3-1.5 times the forecast"),
        "top10_logistic_regression": [
            {"rank": int(r.rank_logistic_regression), "cell": int(r.cell),
             "lat_center": float(r.lat_center), "lon_center": float(r.lon_center),
             "p": round(float(r.p_logistic_regression), 4)} for r in top.itertuples()],
        "code_commit": git_commit(),
    }
    with open(fc_dir / f"forecast_{tag}.json", "w") as f:
        json.dump(meta, f, indent=2)

    label = "PROSPECTIVE" if prospective else "RETROSPECTIVE (events before t only)"
    draw_forecast_map(out, f"{label} forecast for the week {tag} - "
                           f"{(week + pd.Timedelta(days=6)).date()}, data cutoff {cutoff} UTC\n"
                           f"Expected number of cells with M >= {TARGET_MAG:.1f}: "
                           f"{out.p_logistic_regression.sum():.2f} (logistic regression); "
                           f"numbers = top-{N_TOP} cells",
                      fig_dir / f"22_forecast_{tag}.png")
    print(f"{label}: week {tag}, cutoff {cutoff}, {len(fit_rows)} training rows")
    print("Expected positive cells: " + ", ".join(
        f"{k} {v:.2f}" for k, v in meta["expected_positive_cells"].items()))
    print(top[["rank_logistic_regression", "cell", "lat_center", "lon_center",
               "p_logistic_regression", "p_gradient_boosting", "p_climatology"]]
          .to_string(index=False))
    print(f"-> {fc_dir / f'forecast_{tag}.csv'} ({time.time() - started:.0f} s)")
    return meta


def log_likelihood(y, p) -> float:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def score_week(fc: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Brier score, BSS vs climatology, log-likelihood and observed vs expected number of
    positive cells for every model. fc and y are aligned by row."""
    bs_ref = brier(y, fc.p_climatology)
    rows = []
    for name, key in MODEL_KEYS.items():
        bs = brier(y, fc[key])
        rows.append({"model": name, "brier": bs, "bss_vs_climatology": 1 - bs / bs_ref,
                     "log_likelihood": log_likelihood(y, fc[key]),
                     "observed_positive_cells": int(np.sum(y)),
                     "expected_positive_cells": float(fc[key].sum()),
                     "n_cells": int(len(fc)), "primary": name == PRIMARY_MODEL})
    return pd.DataFrame(rows)


def observed_targets(events: pd.DataFrame, cells: pd.Series) -> pd.DataFrame:
    """Per active cell: number and largest magnitude of M >= TARGET_MAG events, and y."""
    big = build_table_mod.assign_cells(events[events.mag >= TARGET_MAG - 1e-9])
    n_lon = build_table_mod.grid_shape()[1]
    big["cell"] = big.i_lat * n_lon + big.i_lon
    g = big.groupby("cell").mag.agg(n_m4="size", max_mag="max")
    obs = g.reindex(cells.to_numpy())
    obs["n_m4"] = obs.n_m4.fillna(0).astype(int)
    obs["y"] = (obs.n_m4 > 0).astype(int)
    return obs.reset_index(names="cell"), big


def cmd_evaluate(week: pd.Timestamp, out_dir) -> pd.DataFrame:
    now = utc_now()
    end = week + pd.Timedelta(days=HORIZON_DAYS)
    if end + pd.Timedelta(days=LATENCY_MARGIN_DAYS) > now:
        raise SystemExit(f"Too early: the week ends {end} UTC and the catalog needs "
                         f"{LATENCY_MARGIN_DAYS} more day; now is {now} UTC.")
    fc_dir, fig_dir = output_dirs(out_dir)
    tag = week.strftime("%Y-%m-%d")
    fc = pd.read_csv(fc_dir / f"forecast_{tag}.csv")
    with open(fc_dir / f"forecast_{tag}.json") as f:
        meta = json.load(f)

    print(f"Downloading EMSC events of the week {week} -> {end} ...")
    events = download_events(week, end)
    obs, big = observed_targets(events, fc.cell)
    fc = fc.merge(obs, on="cell", how="left", validate="one_to_one")

    scores = score_week(fc, fc.y)
    scores.insert(0, "week", tag)
    scores["prospective_forecast"] = meta["prospective"]
    scores["evaluated_utc"] = str(now)
    scores.to_csv(fc_dir / f"evaluation_{tag}.csv", index=False, float_format="%.6g")

    ranks = {k: fc[k].rank(ascending=False, method="min").astype(int)
             for k in MODEL_KEYS.values()}
    pos = fc[fc.y == 1][["cell", "lat_center", "lon_center", "n_m4", "max_mag"]].copy()
    for key in MODEL_KEYS.values():
        pos[key] = fc.loc[pos.index, key]
        pos["rank_" + key[2:]] = ranks[key][pos.index]
    pos.sort_values("rank_logistic_regression").to_csv(
        fc_dir / f"evaluation_{tag}_cells.csv", index=False, float_format="%.6g")
    big = big.assign(active_cell=big.cell.isin(fc.cell))
    big[["event_id", "time", "lat", "lon", "depth", "mag", "mag_type", "cell", "active_cell"]] \
        .to_csv(fc_dir / f"evaluation_{tag}_events.csv", index=False)

    lr = scores.set_index("model").loc[PRIMARY_MODEL]
    label = "prospective" if meta["prospective"] else "retrospective"
    draw_forecast_map(fc, f"Evaluation of the {label} forecast for the week {tag} - "
                          f"{(end - pd.Timedelta(days=1)).date()}: observed "
                          f"{int(lr.observed_positive_cells)} positive cells, expected "
                          f"{lr.expected_positive_cells:.2f}\nLogistic regression: Brier "
                          f"{lr.brier:.4f}, BSS vs climatology {lr.bss_vs_climatology:+.3f}; "
                          f"numbers = top-{N_TOP} forecast cells",
                      fig_dir / f"22_evaluation_{tag}.png", events=big)
    print(scores.drop(columns=["week", "evaluated_utc"]).round(4).to_string(index=False))
    print("Positive cells:\n" + (pos.sort_values("rank_logistic_regression").round(4)
                                 .to_string(index=False) if len(pos) else "  none"))
    print(f"-> {fc_dir / f'evaluation_{tag}.csv'}")
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("forecast", help="issue the forecast for a week (Monday)")
    p.add_argument("--week", required=True)
    p.add_argument("--retrospective", action="store_true",
                   help="allow a week that has already started; uses only events before t")
    p.add_argument("--offline", action="store_true",
                   help="no download (only with --retrospective)")
    p.add_argument("--out-dir", default=None, help="write all outputs here (dry runs)")
    e = sub.add_parser("evaluate", help="score the forecast of a week that has ended")
    e.add_argument("--week", required=True)
    e.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    week = parse_week(args.week)
    if args.command == "forecast":
        return cmd_forecast(week, args.retrospective, args.offline, args.out_dir)
    return cmd_evaluate(week, args.out_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
