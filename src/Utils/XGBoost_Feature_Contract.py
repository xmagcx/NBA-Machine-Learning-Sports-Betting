"""Ordered XGBoost input schema, stored with the booster rather than inferred by width."""

import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import zip_longest
from pathlib import Path


DEFAULT_DATASET = "dataset_2012-26"
CONTRACT_ATTR = "nba_feature_contract"
CONTRACT_VERSION = 1
NON_FEATURES = frozenset({
    "index", "index.1", "Score", "Home-Team-Win", "OU-Cover",
    "TEAM_NAME", "TEAM_NAME.1", "TEAM_ID", "TEAM_ID.1", "Date", "Date.1",
})
REST_COLUMNS = ("Days-Rest-Home", "Days-Rest-Away")
ACCURACY_PATTERN = re.compile(r"XGBoost_(\d+(?:\.\d+)?)%_")


def open_dataset_readonly(path):
    """Open an existing SQLite database without creating or mutating it."""
    uri = Path(path).resolve().as_uri()
    return closing(sqlite3.connect(f"{uri}?mode=ro", uri=True))


def _duplicates(columns):
    return [column for column, count in Counter(columns).items() if count > 1]


def _invalid_columns(columns, source):
    if not columns or any(not isinstance(column, str) or not column.strip() for column in columns):
        return f"{source} feature names must be non-empty strings"
    duplicates = _duplicates(columns)
    if duplicates:
        return f"duplicate {source} features: {', '.join(map(repr, duplicates))}"
    return None


def feature_mismatch(expected, actual, expected_source="training", actual_source="inference"):
    for columns, source in ((expected, expected_source), (actual, actual_source)):
        problem = _invalid_columns(columns, source)
        if problem:
            return problem
    for index, (left, right) in enumerate(zip_longest(expected, actual), 1):
        if left != right:
            left = "<end>" if left is None else repr(left)
            right = "<end>" if right is None else repr(right)
            return f"feature order mismatch at position {index}: expected {left}, got {right}"
    return None


def training_columns(columns, kind):
    excluded = NON_FEATURES | {"OU"} if kind == "ML" else NON_FEATURES
    selected = [column for column in columns if column not in excluded]
    problem = _invalid_columns(selected, "training")
    if problem:
        raise ValueError(problem)
    if kind == "UO" and "OU" not in selected:
        raise ValueError("Missing required totals feature 'OU'.")
    return selected


def live_feature_frames(frame_ml, totals):
    """Name the away half of the live frame and insert the total before rest."""
    columns = list(frame_ml.columns)
    if any(columns.count(rest) != 1 for rest in REST_COLUMNS) or "OU" in columns:
        raise ValueError("XGBoost live feature layout requires one of each rest column and no existing OU.")
    if _duplicates(columns):
        # Older live producers concatenate two copies of the same stat headers.
        # Only suffix when the two complete blocks match, not by guessing which
        # occurrence of an arbitrary duplicate belongs to the away team.
        stats = columns[:-2]
        middle = len(stats) // 2
        home = stats[:middle]
        if (tuple(columns[-2:]) != REST_COLUMNS or home != stats[middle:]
                or _invalid_columns(home, "home") or any(name.endswith(".1") for name in home)):
            raise ValueError("XGBoost live feature layout has ambiguous duplicate columns; supply home stats followed by away stats.")
        columns = [*home, *(f"{name}.1" for name in home), *REST_COLUMNS]
    frame_ml = frame_ml.set_axis(columns, axis=1)
    frame_uo = frame_ml.copy()
    frame_uo.insert(columns.index(REST_COLUMNS[0]), "OU", totals)
    return frame_ml, frame_uo


def store_feature_contract(booster, kind, columns):
    booster.set_attr(**{CONTRACT_ATTR: json.dumps({
        "version": CONTRACT_VERSION, "kind": kind, "columns": list(columns),
    })})


def model_columns(booster, kind, path):
    def invalid(reason):
        return ValueError(f"XGBoost {kind} model {path}: {reason}. Retrain with the current {kind} trainer.")

    raw = booster.attr(CONTRACT_ATTR)
    native = booster.feature_names
    if raw is None:
        if native is None:
            raise invalid("no stored feature order (feature count alone is insufficient)")
        columns = native
    else:
        try:
            contract = json.loads(raw)
        except ValueError as error:
            raise invalid("malformed feature contract JSON") from error
        if (not isinstance(contract, dict) or type(contract.get("version")) is not int
                or contract["version"] != CONTRACT_VERSION or contract.get("kind") != kind
                or not isinstance(contract.get("columns"), list)):
            raise invalid("invalid feature contract version, model kind or columns")
        columns = contract["columns"]
        if native is not None and native != columns:
            raise invalid("feature contract order disagrees with native feature names")

    problem = _invalid_columns(columns, "model")
    if problem:
        raise invalid(f"invalid feature contract: {problem}")
    if len(columns) != booster.num_features():
        raise invalid(f"feature contract has {len(columns)} names for {booster.num_features()} features")
    if ("OU" in columns) != (kind == "UO"):
        raise invalid("feature contract has the wrong OU layout for this model kind")
    return columns


def select_compatible_model(directory, kind, columns):
    """Rank by recency then filename score, but select only an exact schema match."""
    import xgboost as xgb

    def rank(path):
        match = ACCURACY_PATTERN.search(path.name)
        accuracy = float(match.group(1)) if match else 0.0
        return path.stat().st_mtime, accuracy, path.name

    candidates = sorted(directory.glob(f"*_{kind}*.json"), key=rank, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No XGBoost {kind} model found in {directory}")

    rejected = []
    for path in candidates:
        try:
            booster = xgb.Booster()
            booster.load_model(str(path))
            expected = model_columns(booster, kind, path)
        except xgb.core.XGBoostError as error:
            rejected.append(f"XGBoost {kind} model {path}: could not load booster: {error}")
            continue
        except ValueError as error:
            rejected.append(str(error))
            continue
        problem = feature_mismatch(expected, columns, expected_source="model", actual_source="required")
        if problem:
            rejected.append(f"XGBoost {kind} {problem} ({path}).")
            continue
        return booster, path, expected, rejected

    reasons = "\n".join(rejected)
    raise ValueError(f"No compatible XGBoost {kind} model in {directory}. "
                     f"Check the input schema or retrain with the current {kind} trainer.\n{reasons}")
