import argparse
import csv
import sqlite3
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

try:
    import xgboost as xgb
except ImportError:
    xgb = None

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.Utils.XGBoost_Feature_Contract import (
    DEFAULT_DATASET, feature_mismatch, live_feature_frames, model_columns, open_dataset_readonly,
    select_compatible_model, training_columns,
)

DATASET_DB = BASE_DIR / "Data" / "dataset.sqlite"
MODEL_DIR = BASE_DIR / "Models"


def get_table_columns(dataset_name, dataset_db=None):
    path = DATASET_DB if dataset_db is None else dataset_db
    try:
        with open_dataset_readonly(path) as con:
            columns = [name for (name,) in con.execute("SELECT name FROM pragma_table_info(?) ORDER BY cid", (dataset_name,))]
    except (OSError, sqlite3.Error) as error:
        raise ValueError(f"Cannot read dataset database {path}: {error}") from error
    if not columns:
        raise ValueError(f"Dataset table not found: {dataset_name}")
    return columns


def load_frame_columns(path):
    # pandas mangles duplicate headers; compare the actual CSV header instead.
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return next(csv.reader(handle), [])


def load_live_frames():
    from main import create_todays_games_data, load_schedule, DATA_URL, TODAYS_GAMES_URL
    from src.Utils.tools import get_json_data, to_data_frame, get_todays_games_json, create_todays_games

    stats_json = get_json_data(DATA_URL)
    df = to_data_frame(stats_json)
    schedule_df = load_schedule()
    today = datetime.today()
    games = create_todays_games(get_todays_games_json(TODAYS_GAMES_URL))
    data, todays_games_uo, frame_ml, _, _ = create_todays_games_data(
        games, df, None, schedule_df, today
    )
    if frame_ml is None or frame_ml.empty:
        raise RuntimeError("No games found to build inference frames.")
    return live_feature_frames(frame_ml, np.asarray(todays_games_uo, dtype=float))


def find_latest_model(pattern):
    candidates = list(MODEL_DIR.rglob(pattern))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_model(model_path, *, compile):
    # Keep XGBoost-only checks independent of the Keras installation.
    from keras.models import load_model as keras_load_model

    return keras_load_model(model_path, compile=compile)


def describe_model_input(model_path, label):
    if model_path is None:
        print(f"{label} model: not found")
        return True
    try:
        model = load_model(str(model_path), compile=False)
        input_features = model.input_shape[-1]
    except Exception as error:
        # Keras and its backend can raise different exceptions for unreadable artifacts.
        print(f"{label} model load failed ({model_path}): {error}")
        return False
    print(f"{label} model input features: {input_features} ({model_path})")
    return True


def describe_xgb_input(model_path, label, kind, train_cols):
    if xgb is None:
        print(f"{label} model: xgboost not installed")
        return False
    try:
        if model_path is None:
            _, model_path, columns, rejected = select_compatible_model(MODEL_DIR / "XGBoost_Models", kind, train_cols)
            for reason in rejected:
                print(f"Skipping XGBoost candidate: {reason}")
        else:
            booster = xgb.Booster()
            booster.load_model(str(model_path))
            columns = model_columns(booster, kind, model_path)
    except FileNotFoundError:
        print(f"{label} model: not found")
        return model_path is None
    except (ValueError, xgb.core.XGBoostError) as error:
        print(error)
        return False
    print(f"{label} model input features: {len(columns)} ({model_path})")
    return compare_columns(label, train_cols, columns, actual_source="model")


def compare_columns(label, train_cols, infer_cols, actual_source="inference"):
    problem = feature_mismatch(train_cols, infer_cols, actual_source=actual_source)
    print(f"{label} {problem or 'feature order: match'}")
    return problem is None


def main():
    parser = argparse.ArgumentParser(description="Check exact XGBoost feature order and reject duplicate columns or incompatible models.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help=f"Dataset table name (default: {DEFAULT_DATASET}).")
    parser.add_argument("--dataset-db", type=Path, help="Existing SQLite dataset to read (default: Data/dataset.sqlite).")
    parser.add_argument("--frame-ml", help="CSV path with ordered XGBoost moneyline inference headers.")
    parser.add_argument("--frame-uo", help="CSV path with ordered XGBoost totals inference headers.")
    parser.add_argument("--use-live", action="store_true", help="Build inference frames from live data.")
    parser.add_argument("--xgb-only", action="store_true", help="Skip NN model discovery and loading; incompatible with explicit NN model paths.")
    parser.add_argument("--nn-ml-model", help="Path to NN ML model.")
    parser.add_argument("--nn-uo-model", help="Path to NN OU model.")
    parser.add_argument("--xgb-ml-model", help="Path to XGBoost ML model.")
    parser.add_argument("--xgb-uo-model", help="Path to XGBoost OU model.")
    args = parser.parse_args()
    if args.xgb_only:
        if args.nn_ml_model is not None:
            parser.error("--xgb-only cannot be combined with --nn-ml-model")
        if args.nn_uo_model is not None:
            parser.error("--xgb-only cannot be combined with --nn-uo-model")

    try:
        columns = get_table_columns(args.dataset, args.dataset_db)
        train_cols_ml = training_columns(columns, "ML")
        train_cols_uo = training_columns(columns, "UO")
        infer_cols_ml = infer_cols_uo = None
        if args.use_live:
            frame_ml, frame_uo = load_live_frames()
            infer_cols_ml, infer_cols_uo = list(frame_ml.columns), list(frame_uo.columns)
        if args.frame_ml:
            infer_cols_ml = load_frame_columns(args.frame_ml)
        if args.frame_uo:
            infer_cols_uo = load_frame_columns(args.frame_uo)
    except (OSError, ValueError, sqlite3.Error, csv.Error, RuntimeError) as error:
        parser.error(str(error))
    print(f"Training columns ML: {len(train_cols_ml)}")
    print(f"Training columns OU: {len(train_cols_uo)}")

    checks = []
    if infer_cols_ml is not None:
        checks.append(compare_columns("ML", train_cols_ml, infer_cols_ml))
    if infer_cols_uo is not None:
        checks.append(compare_columns("OU", train_cols_uo, infer_cols_uo))

    if not args.xgb_only:
        nn_ml_model = Path(args.nn_ml_model) if args.nn_ml_model else find_latest_model("Trained-Model-ML-*")
        nn_ou_model = Path(args.nn_uo_model) if args.nn_uo_model else find_latest_model("Trained-Model-OU-*")
        checks.append(describe_model_input(nn_ml_model, "NN ML"))
        checks.append(describe_model_input(nn_ou_model, "NN OU"))

    xgb_ml_model = Path(args.xgb_ml_model) if args.xgb_ml_model else None
    xgb_ou_model = Path(args.xgb_uo_model) if args.xgb_uo_model else None
    checks.append(describe_xgb_input(xgb_ml_model, "XGB ML", "ML", train_cols_ml))
    checks.append(describe_xgb_input(xgb_ou_model, "XGB OU", "UO", train_cols_uo))
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
