"""Step 5: Train logistic regression and gradient boosting, choose hyperparameters
on the validation period (2016–2019). The test period is not used here.

Selection criterion: Brier skill score (BSS) against climatology on validation.
Grids are ordered from simple to complex; a setting replaces the current best only if
it improves BSS by more than MIN_GAIN, so ties go to the simpler model.

Outputs:
  results/validation_grid.csv         every hyperparameter setting tried
  results/validation_results.csv      best setting of each model + baselines
  results/selected_params.json        frozen hyperparameters for the final test
  results/figures/06_reliability_validation.png
"""
import itertools
import json

import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from evaluation import (FEATURES, evaluate, fit_climatology, plot_reliability,
                        predict_climatology, time_split)
from models import gradient_boosting, logistic_regression, predict

LR_GRID = {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
GB_GRID = {
    "n_estimators": [25, 50, 100, 300, 600],
    "learning_rate": [0.02, 0.05],
    "num_leaves": [2, 3, 7, 15, 31],
    "min_child_samples": [50, 200, 500],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}


MIN_GAIN = 1e-4


def grid(g: dict):
    keys = list(g)
    for values in itertools.product(*(g[k] for k in keys)):
        yield dict(zip(keys, values))


def main():
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    train, valid, _ = time_split(table)
    p_clim = predict_climatology(fit_climatology(train), valid)

    rows = []
    best = {}
    for name, builder, g in [("Logistic regression", logistic_regression, LR_GRID),
                             ("Gradient boosting", gradient_boosting, GB_GRID)]:
        for params in grid(g):
            model = builder(**params).fit(train[FEATURES], train.y)
            p = predict(model, valid)
            scores = evaluate(valid.y, p, p_clim)
            rows.append({"model": name, "params": json.dumps(params), **scores})
            if name not in best or scores["bss"] > best[name][1]["bss"] + MIN_GAIN:
                best[name] = (params, scores, p)
            print(f"{name:20s} {params} BSS={scores['bss']:.4f} "
                  f"ROC={scores['roc_auc']:.3f} PR={scores['pr_auc']:.3f}", flush=True)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "validation_grid.csv", index=False)

    summary = {"Climatology": evaluate(valid.y, p_clim, p_clim)}
    summary.update({name: scores for name, (_, scores, _) in best.items()})
    summary = pd.DataFrame(summary).T
    summary.index.name = "model"
    summary.to_csv(RESULTS_DIR / "validation_results.csv")
    print("\nValidation (2016–2019):\n" + summary.round(4).to_string())

    with open(RESULTS_DIR / "selected_params.json", "w") as f:
        json.dump({name: params for name, (params, _, _) in best.items()}, f, indent=2)

    forecasts = {"Climatology": p_clim}
    forecasts.update({name: p for name, (_, _, p) in best.items()})
    plot_reliability(forecasts, valid.y, FIGURES_DIR / "06_reliability_validation.png",
                     "Reliability on validation (2016–2019)")


if __name__ == "__main__":
    main()
