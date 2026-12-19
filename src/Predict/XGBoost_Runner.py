import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from colorama import init
from src.Utils.Prediction_Output import build_results, print_results
from src.Utils.XGBoost_Calibration import load_calibrator
from src.Utils.XGBoost_Feature_Contract import (
    feature_mismatch, live_feature_frames, model_columns, select_compatible_model,
)


init()

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "Models" / "XGBoost_Models"

xgb_ml = None
xgb_uo = None
xgb_ml_calibrator = None
xgb_uo_calibrator = None


def _load_models(frame_ml, frame_uo):
    global xgb_ml, xgb_uo, xgb_ml_calibrator, xgb_uo_calibrator
    if xgb_ml is not None and xgb_uo is not None:
        return
    loaded = []
    for kind, frame, num_classes in (("ML", frame_ml, 2), ("UO", frame_uo, 3)):
        booster, path, _, rejected = select_compatible_model(MODEL_DIR, kind, list(frame.columns))
        for reason in rejected:
            print(f"Skipping XGBoost candidate: {reason}", file=sys.stderr)
        loaded.append((booster, load_calibrator(path, booster, num_classes)))
    # Don't cache either model if the pair failed the load-time checks.
    (xgb_ml, xgb_ml_calibrator), (xgb_uo, xgb_uo_calibrator) = loaded


def _predict_probs(model, frame, calibrator=None):
    values = frame.to_numpy(dtype=float)
    if calibrator is not None:
        return calibrator.predict_proba(values)
    return model.predict(xgb.DMatrix(values, feature_names=model.feature_names))


def xgb_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion, *, structured=False):
    # Keep the main.py signature, but an unnamed array cannot establish order.
    frame_ml, frame_uo = live_feature_frames(frame_ml, np.asarray(todays_games_uo, dtype=float))
    _load_models(frame_ml, frame_uo)
    for kind, model, frame in (("ML", xgb_ml, frame_ml), ("UO", xgb_uo, frame_uo)):
        expected = model_columns(model, kind, "selected for live prediction")
        problem = feature_mismatch(expected, list(frame.columns), expected_source="model")
        if problem:
            raise ValueError(f"XGBoost {kind} {problem}. Check the live feature schema or retrain with the current {kind} trainer.")

    ml_predictions_array = _predict_probs(xgb_ml, frame_ml, xgb_ml_calibrator)
    ou_predictions_array = _predict_probs(xgb_uo, frame_uo, xgb_uo_calibrator)

    results = build_results(
        games, todays_games_uo, home_team_odds, away_team_odds, ml_predictions_array, ou_predictions_array,
    )
    if structured:
        return results
    print_results(results, todays_games_uo, ml_predictions_array, kelly_criterion, winner_first=True)
