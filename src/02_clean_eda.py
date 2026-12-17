"""Step 2: Clean the catalog, run exploratory data analysis, estimate the
magnitude of completeness (Mc).

Outputs:
  data/processed/catalog_clean.parquet
  results/figures/01_map.png
  results/figures/02_gutenberg_richter.png
  results/figures/03_mc_over_time.png
  results/figures/04_yearly_counts.png
  results/mc_yearly.csv
  results/b_value_vs_mc.csv
  results/catalog_comparison.csv   (if both catalogs are available)

Mc method: maximum curvature (MAXC) + 0.2 correction (Wiemer & Wyss 2000;
Woessner & Wiemer 2005), i.e. the peak of the magnitude histogram + 0.2,
cross-checked with the stability of the b-value as a function of Mc.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (CATALOG, FEATURE_MC, FIGURES_DIR, PROCESSED_DIR, RAW_DIR, REGION,
                    RESULTS_DIR)

BIN = 0.1
EDA_START = "2005-01-01"


def clean(source: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / f"catalog_{source}.csv")
    n0 = len(df)
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601").dt.tz_localize(None)
    df = df.dropna(subset=["time", "lat", "lon", "mag"])
    df = df[(df.lat >= REGION["lat_min"]) & (df.lat < REGION["lat_max"])
            & (df.lon >= REGION["lon_min"]) & (df.lon < REGION["lon_max"])]
    df["mag"] = (df["mag"] / BIN).round() * BIN  # round to 0.1 steps
    df = df.drop_duplicates("event_id").sort_values("time").reset_index(drop=True)
    print(f"{source}: {n0} -> {len(df)} events after cleaning")
    return df


def mc_maxc(mag: pd.Series) -> float:
    if len(mag) < 50:
        return np.nan
    counts = mag.round(1).value_counts().sort_index()
    return round(float(counts.idxmax()) + 0.2, 1)


def b_value(mag: pd.Series, mc: float) -> float:
    """Aki (1965) maximum-likelihood b-value with binning correction."""
    x = mag[mag >= mc - 1e-9]
    if len(x) < 50:
        return np.nan
    return np.log10(np.e) / (x.mean() - (mc - BIN / 2))


def yearly_mc(df: pd.DataFrame) -> pd.Series:
    return df.groupby(df.time.dt.year)["mag"].apply(mc_maxc)


def plot_gutenberg_richter(df, mc, title, path):
    mag = df["mag"]
    edges = np.arange(mag.min(), mag.max() + BIN, BIN)
    counts = mag.round(1).value_counts().sort_index()
    cumulative = np.array([(mag >= e - 1e-9).sum() for e in edges])
    b = b_value(mag, mc)
    a = np.log10((mag >= mc - 1e-9).sum()) + b * mc

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(counts.index, counts.values, "s", ms=4, color="#999", label="Count per magnitude bin")
    ax.semilogy(edges, cumulative, "o", ms=4, color="#1f5fa8", label="Cumulative count (≥ M)")
    xx = np.linspace(mc, mag.max(), 50)
    ax.semilogy(xx, 10 ** (a - b * xx), "r-", label=f"Gutenberg-Richter fit: b = {b:.2f}")
    ax.axvline(mc, color="k", ls="--", lw=1, label=f"Mc = {mc:.1f}")
    ax.set_xlabel("Magnitude (M)")
    ax.set_ylabel("Number of earthquakes")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return b


def plot_map(df, mc, path):
    d = df[df.mag >= mc]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.scatter(d.lon, d.lat, s=(d.mag - mc + 0.5) ** 2.5, c=d.depth.clip(0, 60), cmap="viridis_r",
               alpha=0.35, linewidths=0)
    big = d[d.mag >= 6.0]
    ax.scatter(big.lon, big.lat, s=120, marker="*", c="red", edgecolors="k", lw=0.5, label="M ≥ 6.0")
    ax.set_xlim(REGION["lon_min"], REGION["lon_max"])
    ax.set_ylim(REGION["lat_min"], REGION["lat_max"])
    ax.set_xticks(range(25, 46, 1), minor=True)
    ax.set_yticks(range(35, 44, 1), minor=True)
    ax.grid(which="minor", alpha=0.2)  # 1° x 1° cell grid
    ax.set_aspect(1 / np.cos(np.radians(39)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"Earthquakes M ≥ {mc:.1f}, {d.time.dt.year.min()}–{d.time.dt.year.max()} "
                 f"({len(d):,} events). Grid = 1°×1° cells")
    ax.legend(loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Compare the available catalogs
    catalogs = {s: clean(s) for s in ("usgs", "emsc") if (RAW_DIR / f"catalog_{s}.csv").exists()}
    mc_table = pd.DataFrame({s: yearly_mc(d) for s, d in catalogs.items()})
    m4_counts = pd.DataFrame({f"{s}_M4+": d[d.mag >= 4].groupby(d.time.dt.year).size()
                              for s, d in catalogs.items()})
    comparison = mc_table.add_prefix("Mc_").join(m4_counts)
    comparison.index.name = "year"
    comparison.to_csv(RESULTS_DIR / "catalog_comparison.csv")
    print(comparison.to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    for s in mc_table:
        ax.plot(mc_table.index, mc_table[s], "o-", label=s.upper())
    ax.axhline(4.0, color="r", ls="--", lw=1, label="Target threshold M 4.0")
    ax.set_xlabel("Year")
    ax.set_ylabel("Magnitude of completeness Mc")
    ax.set_title("Yearly magnitude of completeness (MAXC + 0.2)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_mc_over_time.png", dpi=150)
    plt.close(fig)

    # 2) EDA for the selected catalog
    df = catalogs[CATALOG]
    df.to_parquet(PROCESSED_DIR / "catalog_clean.parquet")
    yearly_mc(df).rename("Mc").to_csv(RESULTS_DIR / "mc_yearly.csv")

    recent = df[df.time >= EDA_START]
    mc_maxc_all = mc_maxc(recent["mag"])
    # MAXC underestimates Mc when years with different Mc are pooled. Check the b-value
    # stability instead: b only settles at ~1.0-1.1 above M ≈ 3.0.
    b_table = pd.Series({mc: b_value(recent["mag"], mc) for mc in np.arange(2.2, 4.05, 0.1).round(1)},
                        name="b").rename_axis("Mc")
    b_table.to_csv(RESULTS_DIR / "b_value_vs_mc.csv")
    print(f"MAXC Mc = {mc_maxc_all}; b(Mc):\n" + b_table.round(2).to_string())
    mc = FEATURE_MC  # conservative Mc valid for every year since 2000
    b = plot_gutenberg_richter(recent, mc, f"Gutenberg-Richter ({CATALOG.upper()}, since 2005, "
                               f"{len(recent):,} events)", FIGURES_DIR / "02_gutenberg_richter.png")
    plot_map(recent, mc, FIGURES_DIR / "01_map.png")

    yearly = df.groupby([df.time.dt.year, pd.cut(df.mag, [0, 3, 4, 5, 10], right=False,
                                                 labels=["M<3", "3–4", "4–5", "M≥5"])],
                        observed=False).size().unstack()
    ax = yearly.plot(kind="bar", stacked=True, figsize=(11, 4), width=0.85,
                     color=["#ccc", "#8fb3de", "#1f5fa8", "#c0392b"])
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of earthquakes")
    ax.set_title(f"Yearly earthquake counts ({CATALOG.upper()})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_yearly_counts.png", dpi=150)
    plt.close()

    print(f"\nSelected catalog: {CATALOG}, Mc = {mc}, b = {b:.2f}")


if __name__ == "__main__":
    main()
