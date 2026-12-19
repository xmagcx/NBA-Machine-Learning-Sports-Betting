import argparse
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(1, str(BASE_DIR))

from src.Utils.Temporal_Evaluation import evaluation_slices, sort_by_game_date, walk_forward_slices
from src.Utils.XGBoost_Feature_Contract import (
    DEFAULT_DATASET, open_dataset_readonly, store_feature_contract, training_columns,
)

DATASET_DB = BASE_DIR / "Data" / "dataset.sqlite"
MODEL_DIR = BASE_DIR / "Models" / "XGBoost_Models"

TARGET_COLUMN = "Home-Team-Win"
DATE_COLUMN = "Date"
MODEL_KIND = "ML"
NUM_CLASSES = 2


def load_dataset(dataset_name, dataset_db=None):
    table = dataset_name.replace('"', '""')
    with open_dataset_readonly(DATASET_DB if dataset_db is None else dataset_db) as con:
        return pd.read_sql_query(f'SELECT * FROM "{table}"', con)


def prepare_data(df):
    data, days = sort_by_game_date(df, DATE_COLUMN)
    y = data[TARGET_COLUMN].astype(int).to_numpy()
    columns = training_columns(list(data.columns), MODEL_KIND)
    return data.loc[:, columns].astype(float), y, days


def compute_sample_weights(y, num_classes):
    counts = np.bincount(y, minlength=num_classes)
    total = len(y)
    class_weights = {
        cls: (total / (num_classes * count)) if count else 1.0
        for cls, count in enumerate(counts)
    }
    return np.array([class_weights[label] for label in y])


def sample_params(rng, seed):
    eta = 10 ** rng.uniform(np.log10(0.003), np.log10(0.3))
    params = {
        "max_depth": int(rng.integers(2, 13)),
        "eta": float(eta),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),
        "colsample_bylevel": float(rng.uniform(0.5, 1.0)),
        "colsample_bynode": float(rng.uniform(0.5, 1.0)),
        "min_child_weight": int(rng.integers(1, 21)),
        "gamma": float(rng.uniform(0.0, 10.0)),
        "max_delta_step": int(rng.integers(0, 11)),
        "max_bin": int(rng.integers(128, 1025)),
        "lambda": float(10 ** rng.uniform(np.log10(0.1), np.log10(10.0))),
        "alpha": float(10 ** rng.uniform(np.log10(0.01), np.log10(5.0))),
        "objective": "multi:softprob",
        "num_class": NUM_CLASSES,
        "eval_metric": ["mlogloss", "merror"],
        "seed": seed,
        "tree_method": "hist",
    }
    num_boost_round = int(rng.integers(300, 2501))
    return params, num_boost_round


def train_model(X_train, y_train, X_val, y_val, params, num_boost_round):
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=compute_sample_weights(y_train, num_classes=NUM_CLASSES))
    dval = xgb.DMatrix(X_val, label=y_val)
    return xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")],
        callbacks=[xgb.callback.EarlyStopping(
            rounds=60, data_name="val", metric_name="mlogloss", save_best=True,
        )],
        verbose_eval=False,
    )


def format_param(value, precision=3):
    formatted = f"{value:.{precision}f}" if isinstance(value, float) else str(value)
    return formatted.replace(".", "p")


class BoosterWrapper:
    def __init__(self, booster, num_class):
        self.booster = booster
        self.classes_ = np.arange(num_class)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return self.booster.predict(xgb.DMatrix(X))


def walk_forward_cv_loss(X, y, folds, params, num_boost_round):
    losses = []
    for train_idx, val_idx in folds:
        model = train_model(X[train_idx], y[train_idx], X[val_idx], y[val_idx], params, num_boost_round)
        val_probs = model.predict(xgb.DMatrix(X[val_idx]))
        loss = log_loss(y[val_idx], val_probs, labels=list(range(NUM_CLASSES)))
        losses.append(loss)
    return float(np.mean(losses)) if losses else None


def main():
    parser = argparse.ArgumentParser(description="Train XGBoost moneyline model with walk-forward CV.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset table name.")
    parser.add_argument("--dataset-db", type=Path, help="Existing SQLite dataset to read (default: Data/dataset.sqlite).")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="Output directory for the model and calibration (default: Models/XGBoost_Models).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--trials", type=int, default=100, help="Number of parameter trials.")
    parser.add_argument("--splits", type=int, default=5, help="Walk-forward CV splits over whole game dates (minimum: 2).")
    parser.add_argument(
        "--calibration",
        default="sigmoid",
        choices=["sigmoid", "isotonic", "none"],
        help="Probability calibration on separate later dates; 'none' skips that partition.",
    )
    args = parser.parse_args()

    try:
        if args.dataset_db is None:
            df = load_dataset(args.dataset)
        else:
            df = load_dataset(args.dataset, args.dataset_db)
    except (OSError, sqlite3.Error, pd.errors.DatabaseError) as error:
        parser.error(f"Cannot read dataset database {args.dataset_db or DATASET_DB}: {error}")
    if df.empty:
        print(f"No rows found for dataset {args.dataset}.")
        return

    try:
        features, y, days = prepare_data(df)
        X = features.to_numpy()
        fit, validation, calibration, test = evaluation_slices(
            days, args.splits, calibrate=args.calibration != "none",
        )
    except ValueError as error:
        parser.error(str(error))

    folds = tuple(walk_forward_slices(days[fit], args.splits))

    rng = np.random.default_rng(args.seed)
    best = {
        "val_loss": float("inf"),
        "params": None,
        "num_boost_round": None,
    }

    for trial in range(1, args.trials + 1):
        params, num_boost_round = sample_params(rng, seed=args.seed + trial)
        val_loss = walk_forward_cv_loss(X[fit], y[fit], folds, params, num_boost_round)
        if val_loss is None:
            continue

        if val_loss < best["val_loss"]:
            best["val_loss"] = val_loss
            best["params"] = params
            best["num_boost_round"] = num_boost_round

        print(f"Trial {trial}/{args.trials}: val log loss {val_loss:.4f}")

    if best["params"] is None:
        print("No valid parameter set found.")
        return

    best_model = train_model(
        X[fit],
        y[fit],
        X[validation],
        y[validation],
        best["params"],
        best["num_boost_round"],
    )

    calibrator = None
    if calibration is None:
        probabilities = best_model.predict(xgb.DMatrix(X[test]))
    else:
        calibrator = CalibratedClassifierCV(
            BoosterWrapper(best_model, NUM_CLASSES),
            method=args.calibration,
            cv="prefit",
        )
        calibrator.fit(X[calibration], y[calibration])
        probabilities = calibrator.predict_proba(X[test])

    y_test = y[test]
    y_pred = np.argmax(probabilities, axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    test_loss = log_loss(y_test, probabilities, labels=list(range(NUM_CLASSES)))

    print(f"Best val log loss: {best['val_loss']:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test log loss: {test_loss:.4f}")

    params = best["params"]
    model_name = (
        f"XGBoost_{accuracy * 100:.1f}%_ML"
        f"_md{params['max_depth']}"
        f"_eta{format_param(params['eta'])}"
        f"_sub{format_param(params['subsample'])}"
        f"_col{format_param(params['colsample_bytree'])}"
        f"_cbl{format_param(params['colsample_bylevel'])}"
        f"_cbn{format_param(params['colsample_bynode'])}"
        f"_mcw{params['min_child_weight']}"
        f"_g{format_param(params['gamma'])}"
        f"_mds{params['max_delta_step']}"
        f"_mb{params['max_bin']}"
        f"_l{format_param(params['lambda'])}"
        f"_a{format_param(params['alpha'])}"
        f"_nb{best['num_boost_round']}.json"
    )
    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / model_name
    store_feature_contract(best_model, MODEL_KIND, features.columns)
    best_model.save_model(str(model_path))
    print(f"Saved model: {model_path}")

    if calibrator is not None:
        calibration_path = model_path.with_name(f"{model_path.stem}_calibration.pkl")
        joblib.dump(calibrator, calibration_path)
        print(f"Saved calibration: {calibration_path}")


if __name__ == "__main__":
    main()
