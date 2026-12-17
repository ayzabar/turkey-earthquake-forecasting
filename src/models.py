"""Model definitions shared by the training, leakage and test scripts."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import SEED
from evaluation import FEATURES

COUNT_FEATURES = ["n7", "n30", "n90", "n365", "nbr_n7", "nbr_n30", "days_since_m4"]


def _log_transform(X: pd.DataFrame) -> pd.DataFrame:
    """Counts are heavily skewed (0 most weeks, hundreds after a large event), so
    linear and distance-based models see log(1 + x). clim_prob is a small probability,
    so it enters on a log scale as well."""
    X = X.copy()
    X[COUNT_FEATURES] = np.log1p(X[COUNT_FEATURES])
    X["clim_prob"] = np.log(X["clim_prob"] + 1e-4)
    return X


def logistic_regression(C: float):
    """"Single neuron": a weighted sum of the features passed through a sigmoid.
    C is the inverse regularisation strength (alpha = 1 / C)."""
    return make_pipeline(FunctionTransformer(_log_transform), StandardScaler(),
                         LogisticRegression(alpha=1.0 / C, max_iter=2000))


def gradient_boosting(**params):
    """LightGBM: an ensemble of small decision trees, each one correcting the
    errors of the previous ones."""
    return LGBMClassifier(objective="binary", random_state=SEED, deterministic=True,
                          force_row_wise=True, n_jobs=4, verbose=-1, subsample_freq=1,
                          **params)


def knn(k: int):
    """k nearest neighbours: the forecast is the share of positive weeks among the
    k most similar training rows."""
    return make_pipeline(FunctionTransformer(_log_transform), StandardScaler(),
                         KNeighborsClassifier(n_neighbors=k, n_jobs=4))


def predict(model, rows: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(rows[FEATURES])[:, 1]
