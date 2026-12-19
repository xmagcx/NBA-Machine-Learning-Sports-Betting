"""Training and inference helpers for trusted local XGBoost calibration sidecars."""

import joblib
import numpy as np
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV


class BoosterWrapper:
    """Expose a native softprob booster as a prefit sklearn estimator."""

    def __init__(self, booster, num_class):
        self.booster = booster
        self.classes_ = np.arange(num_class)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return self.booster.predict(xgb.DMatrix(X, feature_names=self.booster.feature_names))


def calibration_sidecar(model_path):
    return model_path.with_name(f"{model_path.stem}_calibration.pkl")


def load_calibrator(model_path, booster, num_classes):
    """Load a trusted sidecar only when it belongs to the selected booster."""
    path = calibration_sidecar(model_path)
    try:
        try:
            path.lstat()
        except FileNotFoundError:
            return None

        # Joblib can execute code during deserialization. The checks below are
        # for compatibility, not security; only use trusted artifact directories.
        calibrator = joblib.load(path)
        if not isinstance(calibrator, CalibratedClassifierCV) or calibrator.cv != "prefit":
            raise ValueError("expected a prefit CalibratedClassifierCV")
        fitted, = calibrator.calibrated_classifiers_
        wrapper = fitted.estimator
        classes = np.arange(num_classes)
        if (not isinstance(wrapper, BoosterWrapper)
                or not np.array_equal(calibrator.classes_, classes)
                or not np.array_equal(wrapper.classes_, classes)):
            raise ValueError("calibrator estimator or class order is incompatible")
        if wrapper.booster.save_raw(raw_format="json") != booster.save_raw(raw_format="json"):
            raise ValueError("embedded booster does not match the selected model")
        return calibrator
    except Exception as error:
        raise ValueError(f"Cannot use XGBoost calibration {path}. Retrain in a fresh output directory.") from error
