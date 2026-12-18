"""Step 3: Build the cell × week table with features and the target.

Each row = (cell, week start t), where t is every Monday 00:00 UTC.
  Target  y = 1  <=>  the cell has an M >= TARGET_MAG event in [t, t + 7 days).
  Features use only events in [.., t), i.e. strictly BEFORE t.

Features (stage 1):
  n7, n30, n90, n365              : number of M >= Mc events in the cell in the last w days
  mmax7, mmax30, mmax90, mmax365  : largest magnitude in the last w days (0 if none)
  days_since_m4                   : days since the last M >= TARGET_MAG event (capped at 3650)
  nbr_n7, nbr_n30                 : number of M >= Mc events in the 8 neighbouring cells
  clim_prob                       : probability of at least one M >= TARGET_MAG event in a
                                    week, from the cell's long-term rate up to t
                                    (1 - exp(-7·λ), λ = daily rate)

Output: data/processed/table.parquet
"""
import numpy as np
import pandas as pd

from config import (CELL_DEG, DOWNLOAD_END, FEATURE_MC, HISTORY_START, HORIZON_DAYS,
                    PROCESSED_DIR, REGION, TARGET_MAG, TEST_START, TRAIN_START)

WINDOWS = [7, 30, 90, 365]
MAX_DAYS = 3650


def grid_shape():
    n_lat = int(round((REGION["lat_max"] - REGION["lat_min"]) / CELL_DEG))
    n_lon = int(round((REGION["lon_max"] - REGION["lon_min"]) / CELL_DEG))
    return n_lat, n_lon


def assign_cells(df: pd.DataFrame) -> pd.DataFrame:
    n_lat, n_lon = grid_shape()
    df = df.copy()
    df["i_lat"] = ((df.lat - REGION["lat_min"]) // CELL_DEG).astype(int).clip(0, n_lat - 1)
    df["i_lon"] = ((df.lon - REGION["lon_min"]) // CELL_DEG).astype(int).clip(0, n_lon - 1)
    return df


def daily_arrays(df, origin, n_days):
    """Count and max-magnitude arrays of shape (n_lat, n_lon, day)."""
    n_lat, n_lon = grid_shape()
    day = (df.time.dt.normalize() - origin).dt.days.to_numpy()
    ok = (day >= 0) & (day < n_days)
    d, day = df[ok], day[ok]
    count_mc = np.zeros((n_lat, n_lon, n_days), np.int32)
    count_target = np.zeros((n_lat, n_lon, n_days), np.int32)
    max_mag = np.zeros((n_lat, n_lon, n_days), np.float32)
    above_mc = (d.mag >= FEATURE_MC - 1e-9).to_numpy()
    above_target = (d.mag >= TARGET_MAG - 1e-9).to_numpy()
    il, io, m = d.i_lat.to_numpy(), d.i_lon.to_numpy(), d.mag.to_numpy()
    np.add.at(count_mc, (il[above_mc], io[above_mc], day[above_mc]), 1)
    np.add.at(count_target, (il[above_target], io[above_target], day[above_target]), 1)
    np.maximum.at(max_mag, (il[above_mc], io[above_mc], day[above_mc]), m[above_mc])
    return count_mc, count_target, max_mag


def prefix_sum(x):
    """P[..., d] = x[..., :d].sum()  ->  sum over [a, b) = P[b] - P[a]."""
    p = np.zeros(x.shape[:-1] + (x.shape[-1] + 1,), np.int64)
    np.cumsum(x, axis=-1, out=p[..., 1:])
    return p


def neighbour_sum(a):
    """Sum over the 8 neighbours of each cell (excluding itself). a: (n_lat, n_lon, ...)."""
    p = np.pad(a, [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2))
    total = sum(p[1 + di: 1 + di + a.shape[0], 1 + dj: 1 + dj + a.shape[1]]
                for di in (-1, 0, 1) for dj in (-1, 0, 1))
    return total - a


def build_table(df: pd.DataFrame, active_cells=None, end=None) -> pd.DataFrame:
    """Cell x week table with features and target. active_cells: optional list of cell ids
    to keep (default: cells with an M >= TARGET_MAG event before TEST_START in df).
    end: optional end of the data (exclusive, default DOWNLOAD_END); the last week is the
    last Monday t with t + HORIZON_DAYS <= end. Features of week t never depend on end."""
    origin = pd.Timestamp(HISTORY_START)
    end = pd.Timestamp(DOWNLOAD_END if end is None else end)
    n_days = (end - origin).days
    df = assign_cells(df[(df.time >= origin) & (df.time < end)])
    count_mc, count_target, max_mag = daily_arrays(df, origin, n_days)
    P_mc, P_target = prefix_sum(count_mc), prefix_sum(count_target)

    # Week starts: every Monday from TRAIN_START; the target window must end before the data does.
    weeks = pd.date_range(pd.Timestamp(TRAIN_START), end - pd.Timedelta(days=HORIZON_DAYS),
                          freq="W-MON")
    t = (weeks - origin).days.to_numpy()
    assert t.min() >= max(WINDOWS), "HISTORY_START must be earlier to cover the feature windows"

    feats = {}
    for w in WINDOWS:
        feats[f"n{w}"] = P_mc[..., t] - P_mc[..., t - w]
    for w in WINDOWS:  # rolling max over [t - w, t)
        feats[f"mmax{w}"] = np.stack([max_mag[..., ti - w: ti].max(axis=-1) for ti in t], axis=-1)
    # Days since the last M >= TARGET_MAG event before t
    event_day = np.where(count_target > 0, np.arange(n_days), -10 ** 6)
    last_day = np.maximum.accumulate(event_day, axis=-1)   # last event up to and including day d
    feats["days_since_m4"] = np.minimum(t - last_day[..., t - 1], MAX_DAYS)
    feats["nbr_n7"] = neighbour_sum(feats["n7"])
    feats["nbr_n30"] = neighbour_sum(feats["n30"])
    daily_rate = P_target[..., t] / t                     # rate from HISTORY_START up to t
    feats["clim_prob"] = 1 - np.exp(-HORIZON_DAYS * daily_rate)
    y = (P_target[..., t + HORIZON_DAYS] - P_target[..., t]) > 0

    n_lat, n_lon = grid_shape()
    il, io = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    cols = {
        "week": np.tile(weeks.to_numpy(), n_lat * n_lon),
        "i_lat": np.repeat(il.ravel(), len(t)),
        "i_lon": np.repeat(io.ravel(), len(t)),
    }
    for k, v in feats.items():
        cols[k] = v.reshape(-1, len(t)).ravel()
    cols["y"] = y.reshape(-1, len(t)).ravel().astype(np.int8)
    table = pd.DataFrame(cols)
    table["cell"] = table.i_lat * n_lon + table.i_lon
    table["lat_center"] = REGION["lat_min"] + (table.i_lat + 0.5) * CELL_DEG
    table["lon_center"] = REGION["lon_min"] + (table.i_lon + 0.5) * CELL_DEG

    # Active cells: cells with at least one M >= TARGET_MAG event before the test period.
    # (Chosen without looking at test data; removes cells with no seismicity at all.)
    if active_cells is None:
        before = df[(df.time < TEST_START) & (df.mag >= TARGET_MAG - 1e-9)]
        active_cells = set(before.i_lat * n_lon + before.i_lon)
    active = set(active_cells)
    return table[table.cell.isin(active)].reset_index(drop=True)


def main():
    df = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    table = build_table(df)
    table.to_parquet(PROCESSED_DIR / "table.parquet")
    print(f"Table: {len(table):,} rows, {table.cell.nunique()} active cells, "
          f"{table.week.nunique()} weeks")
    print(f"Positive rate (y=1): {table.y.mean():.3%}")
    print(table.groupby(table.week.dt.year).y.mean().map("{:.2%}".format).to_string())


if __name__ == "__main__":
    main()
