import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from colorama import Fore, Style, init, deinit
from keras.models import load_model
from src.Utils import Expected_Value
from src.Utils import Kelly_Criterion as kc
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


def nn_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
    if not len(frame_ml) == len(todays_games_uo) == len(games) == len(home_team_odds) == len(away_team_odds):
        raise ValueError("NN prediction inputs must contain one row per game")
    frame_ml, frame_uo = live_frames(frame_ml, todays_games_uo)
    ml_model, ml_values, ml_diagnostics = _select_model("ML", frame_ml, data)
    ou_model, ou_values, ou_diagnostics = _select_model("OU", frame_uo)
    for message in (*ml_diagnostics, *ou_diagnostics):
        print(message, file=sys.stderr)

    ml_predictions_array = [ml_model.predict(np.array([row])) for row in ml_values]
    ou_predictions_array = [ou_model.predict(np.array([row])) for row in ou_values]

    count = 0
    for game in games:
        home_team = game[0]
        away_team = game[1]
        winner = int(np.argmax(ml_predictions_array[count]))
        under_over = int(np.argmax(ou_predictions_array[count]))
        winner_confidence = ml_predictions_array[count]
        un_confidence = ou_predictions_array[count]
        if winner == 1:
            winner_confidence = round(winner_confidence[0][1] * 100, 1)
            if under_over == 0:
                un_confidence = round(ou_predictions_array[count][0][0] * 100, 1)
                print(
                    Fore.GREEN + home_team + Style.RESET_ALL + Fore.CYAN + f" ({winner_confidence}%)" + Style.RESET_ALL + ' vs ' + Fore.RED + away_team + Style.RESET_ALL + ': ' +
                    Fore.MAGENTA + 'UNDER ' + Style.RESET_ALL + str(todays_games_uo[
                                                                        count]) + Style.RESET_ALL + Fore.CYAN + f" ({un_confidence}%)" + Style.RESET_ALL)
            else:
                un_confidence = round(ou_predictions_array[count][0][1] * 100, 1)
                print(
                    Fore.GREEN + home_team + Style.RESET_ALL + Fore.CYAN + f" ({winner_confidence}%)" + Style.RESET_ALL + ' vs ' + Fore.RED + away_team + Style.RESET_ALL + ': ' +
                    Fore.BLUE + 'OVER ' + Style.RESET_ALL + str(todays_games_uo[
                                                                    count]) + Style.RESET_ALL + Fore.CYAN + f" ({un_confidence}%)" + Style.RESET_ALL)
        else:
            winner_confidence = round(winner_confidence[0][0] * 100, 1)
            if under_over == 0:
                un_confidence = round(ou_predictions_array[count][0][0] * 100, 1)
                print(
                    Fore.RED + home_team + Style.RESET_ALL + ' vs ' + Fore.GREEN + away_team + Style.RESET_ALL + Fore.CYAN + f" ({winner_confidence}%)" + Style.RESET_ALL + ': ' +
                    Fore.MAGENTA + 'UNDER ' + Style.RESET_ALL + str(todays_games_uo[
                                                                        count]) + Style.RESET_ALL + Fore.CYAN + f" ({un_confidence}%)" + Style.RESET_ALL)
            else:
                un_confidence = round(ou_predictions_array[count][0][1] * 100, 1)
                print(
                    Fore.RED + home_team + Style.RESET_ALL + ' vs ' + Fore.GREEN + away_team + Style.RESET_ALL + Fore.CYAN + f" ({winner_confidence}%)" + Style.RESET_ALL + ': ' +
                    Fore.BLUE + 'OVER ' + Style.RESET_ALL + str(todays_games_uo[
                                                                    count]) + Style.RESET_ALL + Fore.CYAN + f" ({un_confidence}%)" + Style.RESET_ALL)
        count += 1
    if kelly_criterion:
        print("------------Expected Value & Kelly Criterion-----------")
    else:
        print("---------------------Expected Value--------------------")
    count = 0
    for game in games:
        home_team = game[0]
        away_team = game[1]
        ev_home = ev_away = 0
        if home_team_odds[count] and away_team_odds[count]:
            ev_home = float(
                Expected_Value.expected_value(ml_predictions_array[count][0][1], int(home_team_odds[count])))
            ev_away = float(
                Expected_Value.expected_value(ml_predictions_array[count][0][0], int(away_team_odds[count])))
        expected_value_colors = {'home_color': Fore.GREEN if ev_home > 0 else Fore.RED,
                                 'away_color': Fore.GREEN if ev_away > 0 else Fore.RED}
        bankroll_descriptor = ' Fraction of Bankroll: '
        bankroll_fraction_home = bankroll_descriptor + str(
            kc.calculate_kelly_criterion(home_team_odds[count], ml_predictions_array[count][0][1])) + '%'
        bankroll_fraction_away = bankroll_descriptor + str(
            kc.calculate_kelly_criterion(away_team_odds[count], ml_predictions_array[count][0][0])) + '%'

        print(home_team + ' EV: ' + expected_value_colors['home_color'] + str(ev_home) + Style.RESET_ALL + (
            bankroll_fraction_home if kelly_criterion else ''))
        print(away_team + ' EV: ' + expected_value_colors['away_color'] + str(ev_away) + Style.RESET_ALL + (
            bankroll_fraction_away if kelly_criterion else ''))
        count += 1

    deinit()
