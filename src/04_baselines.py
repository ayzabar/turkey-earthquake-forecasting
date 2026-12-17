"""Step 4: Baseline forecasts on the validation period.

  constant    : the regional rate of positive weeks, same for every cell and week
                (no spatial and no temporal information)
  climatology : per-cell rate of positive weeks in the training period
                (spatial information only, time-independent; reference for BSS)

The test period is NOT used here; it is evaluated once at the very end.

Outputs:
  results/validation_baselines.csv
  results/figures/05_reliability_baselines.png
"""
import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from evaluation import (evaluate, fit_climatology, plot_reliability, predict_climatology,
                        time_split)


def main():
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    train, valid, _ = time_split(table)
    print(f"train: {train.week.min().date()} – {train.week.max().date()}, {len(train):,} rows, "
          f"positive rate {train.y.mean():.2%}")
    print(f"valid: {valid.week.min().date()} – {valid.week.max().date()}, {len(valid):,} rows, "
          f"positive rate {valid.y.mean():.2%}")

    clim = fit_climatology(train)
    p_clim = predict_climatology(clim, valid)
    forecasts = {
        "Constant": np.full(len(valid), train.y.mean()),
        "Climatology": p_clim,
    }
    results = pd.DataFrame({name: evaluate(valid.y, p, p_clim) for name, p in forecasts.items()}).T
    results.index.name = "model"
    results.to_csv(RESULTS_DIR / "validation_baselines.csv")
    print(results.round(4).to_string())

    plot_reliability({"Climatology": p_clim}, valid.y,
                     FIGURES_DIR / "05_reliability_baselines.png",
                     "Reliability: climatology (validation 2016–2019)")


if __name__ == "__main__":
    main()
