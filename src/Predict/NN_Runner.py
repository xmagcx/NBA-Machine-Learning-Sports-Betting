import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from colorama import init
from keras.models import load_model
from src.Utils.Prediction_Output import build_results, print_results
from src.Utils.NN_Feature_Contract import live_frames, load_preprocessor, row_l2, sidecar_path, transform_live

init()

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "Models"
LEGACY_MODEL_DIR = MODEL_DIR / "NN_Models"
LEGACY_SCORE = re.compile(r"Trained-Model-(?:ML|OU)-(\d+(?:\.\d+)?)")


def _list_model_candidates(prefix):
    candidates = []
    for base in (MODEL_DIR, LEGACY_MODEL_DIR):
        candidates.extend(path for path in base.glob(f"{prefix}*")
                          if path.is_dir() or path.suffix in {".keras", ".h5"})
    return candidates


def _is_contracted(path):
    return "_contract-" in path.stem or sidecar_path(path).exists()


def _rank(path, contracted):
    match = LEGACY_SCORE.match(path.name) if not contracted else None
    score = float(match.group(1)) if match else 0.0
    return (score if 0 <= score <= 100 else 0, path.stat().st_mtime_ns, path.name, str(path))


@lru_cache(maxsize=4)
def _load_model(path, mtime_ns, size):
    return load_model(str(path), compile=False)


def _legacy_inputs(frame, kind, normalized_data):
    raw = frame.to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("legacy preprocessing requires finite inputs")
    values = row_l2(raw)
    if not np.isfinite(values).all():
        raise ValueError("legacy preprocessing produced non-finite inputs")
    if kind == "ML":
        supplied = np.asarray(normalized_data)
        if (supplied.shape != values.shape or not np.isfinite(supplied).all()
                or not np.allclose(supplied, values)):
            raise ValueError("legacy moneyline requires the caller's row-normalized inputs in live column order")
        return supplied
    return values


def _check_model_shape(model, width, kind, contracted):
    shape = model.input_shape
    if not isinstance(shape, tuple) or len(shape) != 2 or shape[-1] != width:
        raise ValueError(f"model input shape {shape!r} does not accept {width} features")
    shape = model.output_shape
    classes = {2} if kind == "ML" else ({3} if contracted else {2, 3})
    if not isinstance(shape, tuple) or len(shape) != 2 or shape[-1] not in classes:
        raise ValueError(f"incompatible model output shape {shape!r}")


def _select_model(kind, frame, normalized_data=None):
    candidates = _list_model_candidates(f"Trained-Model-{kind}-")
    groups = {True: [], False: []}
    for path in candidates:
        groups[_is_contracted(path)].append(path)
    diagnostics = []
    # Contracted artifacts are preferred, not compared with legacy filename scores.
    for contracted in (True, False):
        for path in sorted(groups[contracted], key=lambda path: _rank(path, contracted), reverse=True):
            try:
                if contracted:
                    values = transform_live(load_preprocessor(path, kind), frame)
                else:
                    values = _legacy_inputs(frame, kind, normalized_data)
                stat = path.stat()
                try:
                    model = _load_model(path, stat.st_mtime_ns, stat.st_size)
                except (OSError, TypeError, ValueError, ImportError) as error:
                    raise ValueError(f"Keras could not load artifact in this environment: {error}") from error
                _check_model_shape(model, values.shape[1], kind, contracted)
            except (OSError, TypeError, ValueError) as error:
                diagnostics.append(f"NN {kind} skipped {path.name}: {error}.")
                continue
            if not contracted:
                diagnostics.append(f"Warning: NN {kind} legacy model {path.name}: "
                                   "feature order and training preprocessing are unverified.")
            return model, values, diagnostics
    reasons = " ".join(diagnostics) if diagnostics else f"No candidates in {MODEL_DIR} or {LEGACY_MODEL_DIR}."
    trainer = "ML" if kind == "ML" else "UO"
    raise ValueError(f"No compatible NN {kind} model. {reasons} "
                     f"Use a loadable artifact with its matching sidecar or retrain with NN_Model_{trainer}.py.")


def nn_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion, *, structured=False):
    if not len(frame_ml) == len(todays_games_uo) == len(games) == len(home_team_odds) == len(away_team_odds):
        raise ValueError("NN prediction inputs must contain one row per game")
    frame_ml, frame_uo = live_frames(frame_ml, todays_games_uo)
    ml_model, ml_values, ml_diagnostics = _select_model("ML", frame_ml, data)
    ou_model, ou_values, ou_diagnostics = _select_model("OU", frame_uo)
    for message in (*ml_diagnostics, *ou_diagnostics):
        print(message, file=sys.stderr)

    predict_options = {"verbose": 0} if structured else {}
    ml_predictions_array = [ml_model.predict(np.array([row]), **predict_options)[0] for row in ml_values]
    ou_predictions_array = [ou_model.predict(np.array([row]), **predict_options)[0] for row in ou_values]
    results = build_results(
        games, todays_games_uo, home_team_odds, away_team_odds, ml_predictions_array, ou_predictions_array,
    )
    if structured:
        return results
    print_results(results, todays_games_uo, ml_predictions_array, kelly_criterion, winner_first=False)
