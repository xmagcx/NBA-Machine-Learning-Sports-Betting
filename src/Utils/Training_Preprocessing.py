"""Fit-only preprocessing and date-based holdouts for NN/logistic training."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.Utils.Temporal_Evaluation import walk_forward_slices


class TrainingMedianImputer(TransformerMixin, BaseEstimator):
    """Treat infinities as missing, keeping even entirely missing columns."""

    @staticmethod
    def _finite_features(X):
        return X.astype(float).replace([np.inf, -np.inf], np.nan)

    def fit(self, X, y=None):
        self.medians_ = self._finite_features(X).median().fillna(0)
        return self

    def transform(self, X):
        check_is_fitted(self, "medians_")
        return self._finite_features(X).fillna(self.medians_)


def nn_slices(sorted_days, val_size, test_size):
    if not (0 < val_size < 1) or not (0 < test_size < 1):
        raise ValueError("val_size and test_size must be in (0, 1).")
    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size must be < 1.")

    dates, starts = np.unique(sorted_days, return_index=True)
    count = len(dates)
    if count < 3:
        raise ValueError("Not enough distinct game dates for chronological partitions.")
    test_day = min(count - 1, max(2, int(count * (1 - test_size))))
    val_day = min(test_day - 1, max(1, int(count * (1 - val_size - test_size))))
    val, test = starts[[val_day, test_day]]
    return slice(0, val), slice(val, test), slice(test, None)


def logistic_slices(sorted_days, n_splits, calibrate):
    if n_splits < 2:
        raise ValueError("--splits must be at least 2.")
    dates, starts = np.unique(sorted_days, return_index=True)
    min_fit = n_splits + 1
    if len(dates) < min_fit + 1 + int(calibrate):
        raise ValueError("Not enough distinct game dates for chronological partitions.")

    test_day = max(min_fit + int(calibrate), int(len(dates) * 0.9))
    fit_day = max(min_fit, int(test_day * 0.9)) if calibrate else test_day
    fit_end, test_start = starts[[fit_day, test_day]]
    folds = list(walk_forward_slices(sorted_days[:fit_end], n_splits))
    return slice(0, fit_end), slice(fit_end, test_start), slice(test_start, None), folds
