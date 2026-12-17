"""Step 7: Final evaluation on the test period (2020 onwards), run ONCE.

The hyperparameters are frozen in results/selected_params.json (chosen on validation
by 05_train_models.py). Every model, including climatology, is refit on the
training + validation periods (2005–2019) and evaluated on the test period.
Models must not be changed after looking at these results.

Outputs:
  results/test_results.csv
  results/figures/08_reliability_test.png
  data/processed/test_predictions.parquet   (used by the case study)
"""
import json

import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from evaluation import (FEATURES, evaluate, fit_climatology, plot_reliability,
                        predict_climatology, time_split)
from models import gradient_boosting, logistic_regression, predict

BUILDERS = {"Logistic regression": logistic_regression, "Gradient boosting": gradient_boosting}


def main():
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    train, valid, test = time_split(table)
    fit_rows = pd.concat([train, valid])
    with open(RESULTS_DIR / "selected_params.json") as f:
        params = json.load(f)

    p_clim = predict_climatology(fit_climatology(fit_rows), test)
    forecasts = {"Climatology": p_clim}
    for name, builder in BUILDERS.items():
        model = builder(**params[name]).fit(fit_rows[FEATURES], fit_rows.y)
        forecasts[name] = predict(model, test)

    results = pd.DataFrame({name: evaluate(test.y, p, p_clim) for name, p in forecasts.items()}).T
    results.index.name = "model"
    results.to_csv(RESULTS_DIR / "test_results.csv")
    print(f"Test {test.week.min().date()} – {test.week.max().date()}, {len(test):,} rows, "
          f"positive rate {test.y.mean():.2%}\n" + results.round(4).to_string())

    plot_reliability(forecasts, test.y, FIGURES_DIR / "08_reliability_test.png",
                     f"Reliability on test ({test.week.dt.year.min()}–{test.week.dt.year.max()})")

    out = test[["week", "cell", "i_lat", "i_lon", "lat_center", "lon_center", "y"]].copy()
    for name, p in forecasts.items():
        out["p_" + name.lower().replace(" ", "_")] = np.asarray(p)
    out.to_parquet(PROCESSED_DIR / "test_predictions.parquet")


if __name__ == "__main__":
    main()
