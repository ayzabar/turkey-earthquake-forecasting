"""Step 23: Error analysis - where does the model work, and what does it miss?

Descriptive only: no new models, nothing tuned on the test period. Forecasts are read
from existing files (test: frozen models fit on 2005-2019; validation: fit on 2005-2015).

1. Spatial skill (test, logistic regression (LR) vs climatology):
   each cell's share of the total Brier improvement, sum_weeks(BS_clim - BS_LR) / total
   (shares add up to 100%), for all test years and without 2023; plus per-cell BSS for
   cells with at least MIN_POS_BSS positive weeks.
2. Alarm view: alarm when p_LR >= threshold; the threshold is the 90th percentile of the
   VALIDATION LR forecasts (about 10% of validation cell-weeks are alarms) and is applied
   unchanged to the test period. Test positives are hits (alarm on) or misses; misses and
   hits are compared on mainshock share (Gardner-Knopoff), prior activity, magnitude and
   depth of the largest event of the week. False alarms are split into decaying
   aftershock sequences and other.
3. Rank view (threshold-free): percentile of each positive cell-week's forecast among
   the 136 cells of that week, for LR, ETAS and climatology, mainshock vs aftershock-only.

Inputs:
  data/processed/table.parquet, test_predictions.parquet, pred_baselines.parquet,
  pred_etas.parquet, catalog_declustered.parquet
Outputs:
  results/error_analysis_cells.csv, results/error_analysis_alarm.csv,
  results/error_analysis_rank.csv
  results/figures/24_skill_map.png, 24_hits_misses.png, 24_rank_distribution.png

Run from src/:  ../.venv/bin/python 23_error_analysis.py
"""
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from config import CELL_DEG, FIGURES_DIR, HORIZON_DAYS, PROCESSED_DIR, REGION, RESULTS_DIR, \
    TARGET_MAG

_spec = importlib.util.spec_from_file_location("build_table",
                                               Path(__file__).with_name("03_build_table.py"))
build_table_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_table_mod)

EPS = 1e-9
MIN_POS_BSS = 5          # per-cell BSS shown only for cells with at least this many positives
ALARM_SHARE = 0.10       # share of validation cell-weeks that are alarms
SEQ_DAYS = 90            # false alarm "in a decaying sequence": last M>=4 within SEQ_DAYS days
SEQ_MMAX = 5.0           #   and an M >= SEQ_MMAX in the cell during the past year
EXCLUDED_YEAR = 2023     # Kahramanmaras sequence
TOP_SHARE = 0.10         # "top of the ranking" = top 10% of cells in a week
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FEATURE_COLS = ["n30", "n365", "mmax365", "days_since_m4"]


# --------------------------------------------------------------------------- data
def load_test() -> pd.DataFrame:
    test = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    etas = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet")
    etas = etas[etas.period == "test"][["week", "cell", "p_etas", "y_main", "y"]]
    df = test.merge(etas, on=["week", "cell"], suffixes=("", "_etas"), validate="1:1")
    assert len(df) == len(test) and (df.y == df.y_etas).all()
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    df = df.drop(columns="y_etas").merge(table[["week", "cell"] + FEATURE_COLS],
                                         on=["week", "cell"], validate="1:1")
    return df.merge(largest_event_per_week(), on=["week", "cell"], how="left")


def largest_event_per_week() -> pd.DataFrame:
    """Largest M >= TARGET_MAG event of each cell-week (magnitude, depth, GK mainshock flag).
    Same cell assignment and week window [week, week + 7 days) as the target y."""
    cat = pd.read_parquet(PROCESSED_DIR / "catalog_declustered.parquet")
    ev = build_table_mod.assign_cells(cat[cat.mag >= TARGET_MAG - EPS])
    n_lat, n_lon = build_table_mod.grid_shape()
    day = ev.time.dt.normalize()
    ev["week"] = day - pd.to_timedelta(day.dt.day_of_week, unit="D")   # weeks start on Monday
    ev["cell"] = ev.i_lat * n_lon + ev.i_lon
    ev = ev.sort_values(["mag", "time"], ascending=[False, True])
    top = ev.groupby(["week", "cell"]).first().reset_index()
    return top.rename(columns={"mag": "ev_mag", "depth": "ev_depth",
                               "is_mainshock": "ev_is_mainshock"})[
        ["week", "cell", "ev_mag", "ev_depth", "ev_is_mainshock"]]


# --------------------------------------------------------------------------- 1. spatial
def cell_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(gain=(df.p_climatology - df.y) ** 2 - (df.p_logistic_regression - df.y) ** 2,
                   bs_clim=(df.p_climatology - df.y) ** 2,
                   bs_lr=(df.p_logistic_regression - df.y) ** 2)
    no23 = df[df.week.dt.year != EXCLUDED_YEAR]
    g = df.groupby("cell")
    cells = g.agg(i_lat=("i_lat", "first"), i_lon=("i_lon", "first"),
                  lat_center=("lat_center", "first"), lon_center=("lon_center", "first"),
                  n_weeks=("y", "size"), n_pos=("y", "sum"), n_pos_main=("y_main", "sum"),
                  gain=("gain", "sum"), bs_clim=("bs_clim", "mean"), bs_lr=("bs_lr", "mean"))
    cells["share"] = cells.gain / cells.gain.sum()
    g23 = no23.groupby("cell").gain.sum()
    cells["n_pos_no2023"] = no23.groupby("cell").y.sum()
    cells["gain_no2023"] = g23
    cells["share_no2023"] = g23 / g23.sum()
    cells["bss"] = np.where(cells.n_pos >= MIN_POS_BSS, 1 - cells.bs_lr / cells.bs_clim, np.nan)
    return cells.sort_values("share", ascending=False).reset_index()


def concentration(shares: pd.Series) -> dict:
    s = shares.sort_values(ascending=False).to_numpy()
    cum = np.cumsum(s)
    return {"top5": s[:5].sum(), "top10": s[:10].sum(),
            "n50": int(np.argmax(cum >= 0.5) + 1), "n80": int(np.argmax(cum >= 0.8) + 1),
            "n_negative": int((s < 0).sum()), "neg_total": s[s < 0].sum()}


def grid(cells: pd.DataFrame, col: str) -> np.ndarray:
    n_lat, n_lon = build_table_mod.grid_shape()
    g = np.full((n_lat, n_lon), np.nan)
    g[cells.i_lat, cells.i_lon] = cells[col]
    return g


def plot_skill_map(cells: pd.DataFrame, events: pd.DataFrame, path):
    extent = [REGION["lon_min"], REGION["lon_max"], REGION["lat_min"], REGION["lat_max"]]
    n_lat, n_lon = build_table_mod.grid_shape()
    active = np.zeros((n_lat, n_lon))
    active[cells.i_lat, cells.i_lon] = 1
    panels = [("share", "Share of total Brier improvement\n(test 2020-2026, LR vs climatology)",
               100, "% of total"),
              ("share_no2023", f"Share of Brier improvement\n(test without {EXCLUDED_YEAR})",
               100, "% of total"),
              ("bss", f"Per-cell BSS (cells with >= {MIN_POS_BSS} positive weeks;\n"
                      "grey = fewer, white = no forecast cell)", 1, "BSS")]
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.6))
    for ax, (col, title, scale, label) in zip(axes, panels):
        g = grid(cells, col) * scale
        grey = np.where((active == 1) & np.isnan(g), 1.0, np.nan)
        ax.imshow(grey, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=4,
                  interpolation="nearest")
        lim = np.nanmax(np.abs(g)) if col != "bss" else 0.5
        norm = TwoSlopeNorm(vcenter=0, vmin=-lim if col != "bss" else -0.5, vmax=lim)
        im = ax.imshow(np.clip(g, -lim, lim), origin="lower", extent=extent, cmap="RdBu_r",
                       norm=norm, interpolation="nearest")
        ax.scatter(events.lon, events.lat, s=1.5, c="k", alpha=0.25, lw=0)
        if col != "bss":
            for _, r in cells.nlargest(5, col).iterrows():
                ax.text(r.lon_center, r.lat_center, f"{100 * r[col]:.0f}", ha="center",
                        va="center", fontsize=8, color="k", fontweight="bold")
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_xticks(np.arange(REGION["lon_min"], REGION["lon_max"] + 1, 5))
        ax.set_aspect(1 / np.cos(np.deg2rad(39)))
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(title, fontsize=10)
        cb = fig.colorbar(im, ax=ax, shrink=0.75)
        cb.set_label(label + (" (clipped at +-0.5)" if col == "bss" else ""))
    fig.suptitle("Where does logistic regression beat climatology? "
                 "(dots: test-period M>=4 events; numbers: top-5 cells in %)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- 2. alarms
def alarm_threshold() -> tuple[float, float]:
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    p = base.loc[base.period == "valid", "p_logistic_regression"].to_numpy()
    thr = float(np.quantile(p, 1 - ALARM_SHARE))
    return thr, float(np.mean(p >= thr))


def describe_group(d: pd.DataFrame) -> dict:
    return {"n": len(d),
            "share_mainshock_week": d.y_main.mean(),
            "share_largest_event_is_mainshock": d.ev_is_mainshock.astype(float).mean(),
            "share_n30_zero": (d.n30 == 0).mean(),
            "median_n365": d.n365.median(),
            "mean_n365": d.n365.mean(),
            "median_days_since_m4": d.days_since_m4.median(),
            "share_days_since_m4_le_30": (d.days_since_m4 <= 30).mean(),
            "share_mmax365_ge_5": (d.mmax365 >= SEQ_MMAX).mean(),
            "median_event_mag": d.ev_mag.median(),
            "share_event_mag_ge_5": (d.ev_mag >= 5).mean(),
            "median_event_depth_km": d.ev_depth.median(),
            "share_year_2023": (d.week.dt.year == EXCLUDED_YEAR).mean(),
            "median_p_lr": d.p_logistic_regression.median(),
            "median_p_clim": d.p_climatology.median()}


def alarm_analysis(df: pd.DataFrame, thr: float, valid_share: float):
    df = df.assign(alarm=df.p_logistic_regression >= thr)
    pos = df[df.y == 1]
    hits, misses = pos[pos.alarm], pos[~pos.alarm]
    fa = df[df.alarm & (df.y == 0)]
    in_seq = (fa.days_since_m4 <= SEQ_DAYS) & (fa.mmax365 >= SEQ_MMAX)
    recent = (fa.days_since_m4 <= SEQ_DAYS) & ~in_seq
    summary = {
        "threshold_p_lr": thr, "valid_alarm_share": valid_share,
        "test_alarm_share": df.alarm.mean(), "test_n_alarms": int(df.alarm.sum()),
        "test_n_positives": len(pos), "test_n_hits": len(hits), "test_n_misses": len(misses),
        "hit_rate": len(hits) / len(pos), "precision": len(hits) / df.alarm.sum(),
        "base_rate": df.y.mean(),
        "hit_rate_mainshock_weeks": pos[pos.y_main == 1].alarm.mean(),
        "hit_rate_aftershock_only_weeks": pos[pos.y_main == 0].alarm.mean(),
        "hit_rate_without_2023": pos[pos.week.dt.year != EXCLUDED_YEAR].alarm.mean(),
        "share_misses_mainshock_week": misses.y_main.mean(),
        "share_misses_mainshock_and_n30_zero": ((misses.y_main == 1) & (misses.n30 == 0)).mean(),
        "false_alarms": len(fa),
        "false_alarm_share_decaying_sequence": in_seq.mean(),
        "false_alarm_share_recent_m4_no_m5": recent.mean(),
        "false_alarm_share_other": (~in_seq & ~recent).mean(),
    }
    rows = [{"section": "summary", "group": "all", "metric": k, "value": v}
            for k, v in summary.items()]
    for name, d in [("hits", hits), ("misses", misses), ("all_positives", pos),
                    ("false_alarms", fa)]:
        rows += [{"section": "characteristics", "group": name, "metric": k, "value": v}
                 for k, v in describe_group(d).items()]
    return pd.DataFrame(rows), summary, hits, misses, fa


def plot_hits_misses(hits, misses, fa, summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    labels = [f"Hits\n(n={len(hits)})", f"Misses\n(n={len(misses)})"]
    main = np.array([hits.y_main.mean(), misses.y_main.mean()])
    x = np.arange(2)
    ax.bar(x, main, 0.55, color=ORANGE, label="Week has a GK mainshock M>=4",
           edgecolor="white", linewidth=2)
    ax.bar(x, 1 - main, 0.55, bottom=main, color=BLUE, label="Aftershocks only",
           edgecolor="white", linewidth=2)
    for xi, m in zip(x, main):
        ax.text(xi, m / 2, f"{m:.0%}", ha="center", va="center", color="white", fontsize=10)
        ax.text(xi, m + (1 - m) / 2, f"{1 - m:.0%}", ha="center", va="center", color="white",
                fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of test positive cell-weeks")
    ax.set_title(f"Alarm rule p_LR >= {summary['threshold_p_lr']:.4f}\n"
                 f"(top {ALARM_SHARE:.0%} on validation; hit rate {summary['hit_rate']:.0%})",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)

    ax = axes[1]
    bins = np.r_[0, 7, 30, 90, 365, 1000, 3650.5]
    bin_labels = ["<=7", "8-30", "31-90", "91-365", "366-1000", ">1000"]
    for k, (d, name, c) in enumerate([(hits, "Hits", BLUE), (misses, "Misses", ORANGE)]):
        frac = np.histogram(d.days_since_m4, bins=bins)[0] / len(d)
        ax.bar(np.arange(len(frac)) + (k - 0.5) * 0.38, frac, 0.36, color=c, label=name)
    ax.set_xticks(np.arange(len(bin_labels)), bin_labels)
    ax.set_xlabel("Days since the previous M>=4 in the cell (at forecast time)")
    ax.set_ylabel("Share of group")
    ax.set_title("Prior activity: hits follow recent M>=4, misses come from quiet cells",
                 fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    cats = [summary["false_alarm_share_decaying_sequence"],
            summary["false_alarm_share_recent_m4_no_m5"], summary["false_alarm_share_other"]]
    names = [f"Decaying sequence\n(last M4 <= {SEQ_DAYS} d,\nM>={SEQ_MMAX:.0f} in past year)",
             f"Recent M4 <= {SEQ_DAYS} d,\nno M>={SEQ_MMAX:.0f}", "Other\n(no M4 for > 90 d)"]
    bars = ax.bar(np.arange(3), cats, 0.55, color=[BLUE, AQUA, ORANGE])
    ax.bar_label(bars, labels=[f"{c:.0%}" for c in cats], fontsize=9, padding=2)
    ax.set_xticks(np.arange(3), names, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of false alarms")
    ax.set_title(f"False alarms (alarm, no M>=4 event; n={len(fa)})", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- 3. ranks
RANK_MODELS = {"Logistic regression": "p_logistic_regression", "ETAS": "p_etas",
               "Climatology": "p_climatology"}


def rank_analysis(df: pd.DataFrame):
    """Percentile of each cell's forecast among the cells of the same week (1 = highest).
    Ties get the average rank."""
    for col in RANK_MODELS.values():
        df["rank_" + col] = df.groupby("week")[col].rank(pct=True, method="average")
    pos = df[df.y == 1].copy()
    pos["kind"] = np.where(pos.y_main == 1, "mainshock week", "aftershock-only week")
    rows = []
    for name, col in RANK_MODELS.items():
        r = pos["rank_" + col]
        for kind, mask in [("all positives", np.ones(len(pos), bool)),
                           ("mainshock week", pos.y_main == 1),
                           ("aftershock-only week", pos.y_main == 0),
                           ("mainshock week, n30 == 0", (pos.y_main == 1) & (pos.n30 == 0))]:
            v = r[mask]
            rows.append({"model": name, "group": kind, "n": len(v),
                         "median_percentile": v.median(), "mean_percentile": v.mean(),
                         "share_top10pct": (v > 1 - TOP_SHARE).mean(),
                         "share_bottom50pct": (v <= 0.5).mean()})
    return pd.DataFrame(rows), pos


def plot_ranks(pos: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, (name, col) in zip(axes, RANK_MODELS.items()):
        for k, (kind, c) in enumerate([("mainshock week", ORANGE),
                                       ("aftershock-only week", BLUE)]):
            v = pos.loc[pos.kind == kind, "rank_" + col]
            frac = np.histogram(v, bins=bins)[0] / len(v)
            ax.bar(bins[:-1] + 0.05 + (k - 0.5) * 0.04, frac, 0.038, color=c,
                   label=f"{kind} (n={len(v)}, median {v.median():.2f})")
        ax.axhline(0.1, color="grey", lw=0.8, ls=":")
        ax.set_xlabel("Percentile of the forecast among the 136 cells that week")
        ax.set_title(name, fontsize=11)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Share of positive cell-weeks")
    fig.suptitle("Rank of the true positive cell among all cells, test period "
                 "(1 = highest forecast; dotted line = random ranking)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def place_hint(lat: float, lon: float) -> str:
    """Rough place names for the summary print (1x1 degree cell centres)."""
    hints = {(37.5, 36.5): "Kahramanmaras / Osmaniye", (37.5, 37.5): "Pazarcik / Gaziantep",
             (37.5, 38.5): "Adiyaman / Sanliurfa", (38.5, 37.5): "Elbistan / Malatya west",
             (38.5, 38.5): "Malatya", (38.5, 39.5): "Elazig", (36.5, 36.5): "Hatay",
             (38.5, 40.5): "Bingol", (39.5, 39.5): "Erzincan", (38.5, 42.5): "Bitlis",
             (38.5, 43.5): "Van", (39.5, 43.5): "Agri", (38.5, 44.5): "Khoy (Iran) / Van east",
             (39.5, 28.5): "Sindirgi / Simav", (39.5, 29.5): "Kutahya", (39.5, 27.5): "Balikesir",
             (40.5, 27.5): "Marmara Sea", (40.5, 28.5): "Marmara Sea (Silivri)",
             (40.5, 29.5): "Izmit / Bursa", (38.5, 27.5): "Izmir / Manisa",
             (38.5, 26.5): "Karaburun / Seferihisar", (37.5, 26.5): "Samos",
             (37.5, 27.5): "Aydin", (37.5, 29.5): "Denizli", (39.5, 26.5): "Lesbos / Ayvalik",
             (39.5, 25.5): "North Aegean (Lemnos)", (36.5, 25.5): "Santorini / Amorgos",
             (36.5, 26.5): "Astypalaia", (36.5, 27.5): "Kos / Datca / Nisyros",
             (36.5, 28.5): "Rhodes / Marmaris", (35.5, 25.5): "Crete (central)",
             (35.5, 26.5): "Crete (east) / Kasos", (35.5, 27.5): "Karpathos"}
    return hints.get((lat, lon), "")


def main():
    df = load_test()
    pos = df[df.y == 1]
    assert pos.ev_mag.notna().all(), "every positive cell-week must have an M>=4 event"

    # 1. spatial skill
    cells = cell_table(df)
    cells["place_hint"] = [place_hint(a, b) for a, b in zip(cells.lat_center, cells.lon_center)]
    cells.to_csv(RESULTS_DIR / "error_analysis_cells.csv", index=False)
    cat = pd.read_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    events = cat[(cat.mag >= TARGET_MAG - EPS) & (cat.time >= df.week.min())
                 & (cat.time < df.week.max() + pd.Timedelta(days=HORIZON_DAYS))]
    plot_skill_map(cells, events, FIGURES_DIR / "24_skill_map.png")
    conc, conc23 = concentration(cells.share), concentration(cells.share_no2023)

    # 2. alarms
    thr, valid_share = alarm_threshold()
    alarm_df, s, hits, misses, fa = alarm_analysis(df, thr, valid_share)
    alarm_df.to_csv(RESULTS_DIR / "error_analysis_alarm.csv", index=False)
    plot_hits_misses(hits, misses, fa, s, FIGURES_DIR / "24_hits_misses.png")

    # 3. ranks
    rank_df, rpos = rank_analysis(df)
    rank_df.to_csv(RESULTS_DIR / "error_analysis_rank.csv", index=False)
    plot_ranks(rpos, FIGURES_DIR / "24_rank_distribution.png")

    # 4. summary
    print(f"Test {df.week.min().date()} - {df.week.max().date()}: {len(df):,} cell-weeks, "
          f"{len(pos)} positives ({pos.y_main.mean():.0%} with a GK mainshock)")
    print("\n1. Spatial skill (share of total Brier improvement, LR vs climatology)")
    print(cells.head(10)[["cell", "lat_center", "lon_center", "n_pos", "share", "share_no2023",
                          "bss", "place_hint"]].round(3).to_string(index=False))
    for name, c in [("all years", conc), (f"without {EXCLUDED_YEAR}", conc23)]:
        print(f"  {name}: top 5 cells {c['top5']:.0%}, top 10 {c['top10']:.0%}; "
              f"{c['n50']} cells reach 50%, {c['n80']} reach 80%; {c['n_negative']} cells "
              f"negative (sum {c['neg_total']:.0%})")
    print(f"  cells with >= {MIN_POS_BSS} positives: {cells.bss.notna().sum()}, BSS > 0 in "
          f"{(cells.bss > 0).sum()}")
    print(f"\n2. Alarm rule p_LR >= {thr:.5f} (validation alarm share {valid_share:.1%}, "
          f"test {s['test_alarm_share']:.1%})")
    print(f"  hits {s['test_n_hits']} / misses {s['test_n_misses']} of {s['test_n_positives']} "
          f"positives -> hit rate {s['hit_rate']:.1%}, precision {s['precision']:.1%} "
          f"(base rate {s['base_rate']:.1%})")
    print(f"  hit rate: mainshock weeks {s['hit_rate_mainshock_weeks']:.1%}, aftershock-only "
          f"weeks {s['hit_rate_aftershock_only_weeks']:.1%}, without 2023 "
          f"{s['hit_rate_without_2023']:.1%}")
    ch = alarm_df[alarm_df.section == "characteristics"].pivot(index="metric", columns="group",
                                                               values="value")
    print(ch[["hits", "misses", "false_alarms"]].round(3).to_string())
    print(f"  false alarms {s['false_alarms']}: decaying sequence "
          f"{s['false_alarm_share_decaying_sequence']:.0%}, recent M4 without M5 "
          f"{s['false_alarm_share_recent_m4_no_m5']:.0%}, other "
          f"{s['false_alarm_share_other']:.0%}")
    print("\n3. Rank of positive cell-weeks among the 136 cells of the week")
    print(rank_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
