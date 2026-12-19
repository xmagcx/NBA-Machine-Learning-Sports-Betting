"""Fit-only preprocessing shared by NN training and prediction."""

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

from src.Utils.Training_Preprocessing import TrainingMedianImputer


VERSION = 1
ARTIFACT_TAG = f"_contract-v{VERSION}"
IMPUTER = "finite-fit-median-zero-if-empty"
NORMALIZER = "row-l2-zero-unchanged"
REST_COLUMNS = ("Days-Rest-Home", "Days-Rest-Away")


def row_l2(values):
    norms = np.linalg.norm(values, ord=2, axis=1, keepdims=True)
    return values / np.where(norms == 0, 1, norms)


def transform(imputer, frame):
    return row_l2(imputer.transform(frame).to_numpy())


def _check_columns(columns):
    if (not isinstance(columns, list) or not columns
            or not all(isinstance(name, str) and name.strip() for name in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("feature names must be unique non-empty strings")


def fit_preprocessor(frame):
    _check_columns(list(frame.columns))
    return TrainingMedianImputer().fit(frame)


def live_frames(frame_ml, totals):
    columns = list(frame_ml.columns)
    if "OU" in columns:
        raise ValueError("NN moneyline input must not contain OU")
    if any(count > 1 for count in Counter(columns).values()):
        stats = columns[:-2]
        middle = len(stats) // 2
        home = stats[:middle]
        if tuple(columns[-2:]) != REST_COLUMNS or home != stats[middle:]:
            raise ValueError("NN live feature layout has ambiguous duplicate columns")
        _check_columns(home)
        if any(name.endswith(".1") for name in home):
            raise ValueError("NN live feature layout has ambiguous away suffixes")
        columns = [*home, *(f"{name}.1" for name in home), *REST_COLUMNS]
    _check_columns(columns)
    frame_ml = frame_ml.set_axis(columns, axis=1)
    return frame_ml, frame_ml.assign(OU=np.asarray(totals))


def sidecar_path(path):
    return path.with_suffix(path.suffix + ".preprocess.json")


def _model_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as model:
        for chunk in iter(lambda: model.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_with_preprocessor(model, path, kind, imputer, validation_loss):
    sidecar = sidecar_path(path)
    if sidecar.exists():
        raise FileExistsError(sidecar)
    # Reserve the destination exclusively before Keras writes the archive.
    path.touch(exist_ok=False)
    model.save(path)
    metadata = {
        "version": VERSION,
        "kind": kind,
        "columns": list(imputer.medians_.index),
        "medians": imputer.medians_.to_list(),
        "imputer": IMPUTER,
        "normalizer": NORMALIZER,
        "selection": {"metric": "validation_loss", "value": validation_loss},
        "model_sha256": _model_digest(path),
    }
    with sidecar.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, allow_nan=False, indent=2) + "\n")


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except OverflowError:
        return False


def load_preprocessor(path, kind):
    try:
        metadata = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError("missing preprocessing sidecar") from error
    if (not isinstance(metadata, dict) or type(metadata.get("version")) is not int
            or metadata["version"] != VERSION or metadata.get("kind") != kind
            or metadata.get("imputer") != IMPUTER or metadata.get("normalizer") != NORMALIZER):
        raise ValueError("invalid preprocessing version, kind, imputer, or normalizer")
    columns = metadata.get("columns")
    _check_columns(columns)
    if ("OU" in columns) != (kind == "OU"):
        raise ValueError("invalid OU feature for model kind")
    medians = metadata.get("medians")
    if (not isinstance(medians, list) or len(medians) != len(columns)
            or not all(_finite_number(value) for value in medians)):
        raise ValueError("expected one finite fit median per feature")
    selection = metadata.get("selection")
    if (not isinstance(selection, dict) or selection.get("metric") != "validation_loss"
            or not _finite_number(selection.get("value"))):
        raise ValueError("invalid validation selection metadata")
    if metadata.get("model_sha256") != _model_digest(path):
        raise ValueError("sidecar does not match model bytes")
    imputer = TrainingMedianImputer()
    imputer.medians_ = pd.Series(medians, index=columns, dtype=float)
    return imputer


def transform_live(imputer, frame):
    columns = list(imputer.medians_.index)
    missing = [name for name in columns if name not in frame.columns]
    extra = [name for name in frame.columns if name not in columns]
    if missing or extra:
        raise ValueError(f"feature mismatch: missing {missing!r}; unexpected {extra!r}")
    values = transform(imputer, frame.loc[:, columns])
    if not np.isfinite(values).all():
        raise ValueError("preprocessing produced non-finite inputs")
    return values
