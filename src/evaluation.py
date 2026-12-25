"""Time-based split and evaluation metrics shared by all models.

Main metric: Brier skill score (BSS) against the climatology forecast.
  Brier score  BS  = mean((p - y)^2)            lower is better, 0 is perfect
  Skill score  BSS = 1 - BS_model / BS_ref      0 = as good as the reference, 1 = perfect,
                                                < 0 = worse than the reference
Accuracy is deliberately not used to compare models: with ~1.5% positives, always predicting
"no earthquake" already gives ~98.5% accuracy.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import HORIZON_DAYS, TEST_START, TRAIN_START, VALID_START

FEATURES = ["n7", "n30", "n90", "n365", "mmax7", "mmax30", "mmax90", "mmax365",
            "days_since_m4", "nbr_n7", "nbr_n30", "clim_prob"]


def time_split(table: pd.DataFrame):
    """Train < validation < test, no overlap. A row's target window is
    [week, week + 7 days); a row belongs to a period only if its whole target
    window lies inside that period."""
    end = table.week + pd.Timedelta(days=HORIZON_DAYS)
    train = table[(table.week >= TRAIN_START) & (end <= VALID_START)]
    valid = table[(table.week >= VALID_START) & (end <= TEST_START)]
    test = table[table.week >= TEST_START]
    return train, valid, test


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def brier_skill(y, p, p_ref) -> float:
    return 1.0 - brier(y, p) / brier(y, p_ref)


def evaluate(y, p, p_ref) -> dict:
    """All stage-1 metrics for one forecast. p_ref is the climatology forecast."""
    return {
        "brier": brier(y, p),
        "bss": brier_skill(y, p, p_ref),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "mean_forecast": float(np.mean(p)),
        "event_rate": float(np.mean(y)),
    }


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Sorts the forecasts into n_bins equal-size groups (by forecast probability)
    and compares the mean forecast with the observed event frequency in each group."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df.p.rank(method="first"), n_bins, labels=False)
    return df.groupby("bin").agg(mean_forecast=("p", "mean"), observed=("y", "mean"),
                                 n=("y", "size")).reset_index(drop=True)


def plot_reliability(forecasts: dict, y, path, title, n_bins: int = 10):
    """forecasts: {model name: predicted probabilities}."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    top = 0.0
    for name, p in forecasts.items():
        r = reliability_table(y, p, n_bins)
        ax.plot(r.mean_forecast, r.observed, "o-", label=name)
        top = max(top, r.mean_forecast.max(), r.observed.max())
    top = min(1.0, top * 1.1)
    ax.plot([0, top], [0, top], "k--", lw=1, label="Perfect calibration")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Forecast probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


PRIOR_WEEKS = 10  # shrinkage strength of the climatology towards the regional mean


def fit_climatology(train: pd.DataFrame) -> pd.Series:
    """Climatology (time-independent Poisson baseline): for each cell, the fraction
    of training weeks with an M >= 4 event. Cells with few or no events are shrunk
    towards the regional mean, so no cell gets probability exactly 0:
        p_cell = (positive weeks + PRIOR_WEEKS * regional rate) / (weeks + PRIOR_WEEKS)
    """
    regional = train.y.mean()
    g = train.groupby("cell").y.agg(["sum", "size"])
    return (g["sum"] + PRIOR_WEEKS * regional) / (g["size"] + PRIOR_WEEKS)


def predict_climatology(clim: pd.Series, rows: pd.DataFrame) -> np.ndarray:
    return rows.cell.map(clim).fillna(clim.mean()).to_numpy()


def threshold_metrics(y, p, threshold: float) -> dict:
    """Turns the probabilities into yes/no alarms (p >= threshold) and counts the four cases.
      precision = TP / (TP + FP)   share of the alarms that were right
      recall    = TP / (TP + FN)   share of the positive rows that were caught
      F1        = 2 * precision * recall / (precision + recall) = 2 TP / (2 TP + FP + FN)
    Precision is undefined (NaN) when there is no alarm."""
    y = np.asarray(y).astype(bool)
    alarm = np.asarray(p, float) >= threshold
    tp, fp = int((alarm & y).sum()), int((alarm & ~y).sum())
    fn, tn = int((~alarm & y).sum()), int((~alarm & ~y).sum())
    return {
        "threshold": threshold, "alarms": tp + fp, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "accuracy": (tp + tn) / len(y),
    }
