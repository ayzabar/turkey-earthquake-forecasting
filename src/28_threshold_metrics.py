"""Step 28: From probabilities to yes/no alarms: confusion matrix, precision, recall and F1.

The project forecasts probabilities, and the main metric (Brier skill score) needs no
threshold. This script shows what happens when a threshold is applied: the same forecasts
give very different precision, recall and F1, so the threshold is a decision of the user
of the forecast (cost of a false alarm vs cost of a miss), not a property of the model.

Thresholds:
  - fixed round values: 0.50, 0.20, 0.10, 0.05
  - best F1 on validation, applied unchanged to the test period
  - top 10% of the validation forecasts (the alarm rule of 23_error_analysis.py)
No threshold is chosen on the test period, and no model is refit: the saved forecasts of
steps 10 and 11 are only read. This is a descriptive analysis added after the final test.

Outputs:
  results/threshold_metrics.csv
  results/figures/29_threshold_metrics.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from evaluation import threshold_metrics

MODELS = {"p_climatology": "Climatology", "p_logistic_regression": "Logistic regression",
          "p_gradient_boosting": "Gradient boosting", "p_etas": "ETAS"}
FIXED = [0.50, 0.20, 0.10, 0.05]
ALARM_SHARE = 0.10
N_CANDIDATES = 4000


def load_forecasts() -> pd.DataFrame:
    base = pd.read_parquet(PROCESSED_DIR / "pred_baselines.parquet")
    etas = pd.read_parquet(PROCESSED_DIR / "pred_etas.parquet")[["week", "cell", "p_etas"]]
    return base.merge(etas, on=["week", "cell"], validate="1:1")


def best_f1_threshold(y, p) -> float:
    """Tries N_CANDIDATES quantiles of the forecasts (upper half) and keeps the best F1."""
    candidates = np.unique(np.quantile(p, np.linspace(0.5, 0.99995, N_CANDIDATES)))
    return float(max(candidates, key=lambda c: threshold_metrics(y, p, c)["f1"]))


def plot(test: pd.DataFrame, path):
    col = "p_logistic_regression"
    grid = np.geomspace(0.005, 0.7, 120)
    curve = pd.DataFrame([threshold_metrics(test.y, test[col], t) for t in grid])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for metric, color in [("recall", "#1f5fa8"), ("precision", "#d9822b"), ("f1", "#222222")]:
        ax.plot(curve.threshold, curve[metric], color=color, lw=2, label=metric.replace("f1", "F1"))
    for t in (0.02, 0.10, 0.50):
        ax.axvline(t, color="#999999", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["1%", "2%", "5%", "10%", "20%", "50%"])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_xlabel("Alarm threshold (forecast probability)")
    ax.set_ylabel("Score")
    ax.set_title("Same forecasts, different thresholds (logistic regression, test period)", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = load_forecasts()
    valid, test = df[df.period == "valid"], df[df.period == "test"]
    rows = []
    for col, name in MODELS.items():
        rules = {f"fixed {t:.2f}": t for t in FIXED}
        rules["best F1 on validation"] = best_f1_threshold(valid.y, valid[col])
        rules["top 10% of validation"] = float(np.quantile(valid[col], 1 - ALARM_SHARE))
        for rule, t in rules.items():
            for period, d in [("validation", valid), ("test", test)]:
                rows.append({"model": name, "rule": rule, "period": period,
                             **threshold_metrics(d.y, d[col], t)})
    # Reference: never raising an alarm (why accuracy is not used in this project)
    rows.append({"model": "Always no", "rule": "no alarm", "period": "test",
                 **threshold_metrics(test.y, np.zeros(len(test)), 0.5)})
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "threshold_metrics.csv", index=False)
    print(results[results.period == "test"].drop(columns="period").round(3).to_string(index=False))
    plot(test, FIGURES_DIR / "29_threshold_metrics.png")


if __name__ == "__main__":
    main()
