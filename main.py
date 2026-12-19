import argparse
import json
import sys
from contextlib import redirect_stdout
from math import isfinite
from datetime import datetime, timezone

import pandas as pd
import tensorflow as tf
from colorama import Fore, Style

from src.DataProviders.SbrOddsProvider import SbrOddsProvider
from src.Predict import NN_Runner, XGBoost_Runner
from src.Utils.Game_Rest import ScheduleRest
from src.Utils.Team_Identity import TeamSnapshot
from src.Utils.tools import (
    create_todays_games_from_odds,
    get_json_data,
    to_data_frame,
    get_todays_games_json,
    create_todays_games,
)

TODAYS_GAMES_URL = "https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/2026/scores/00_todays_scores.json"
DATA_URL = "https://stats.nba.com/stats/leaguedashteamstats?Conference=&DateFrom=&DateTo=&Division=&GameScope=&GameSegment=&Height=&ISTRound=&LastNGames=0&LeagueID=00&Location=&MeasureType=Base&Month=0&OpponentTeamID=0&Outcome=&PORound=0&PaceAdjust=N&PerMode=PerGame&Period=0&PlayerExperience=&PlayerPosition=&PlusMinus=N&Rank=N&Season=2026-27&SeasonSegment=&SeasonType=Regular%20Season&ShotClockRange=&StarterBench=&TeamID=0&TwoWay=0&VsConference=&VsDivision="
SCHEDULE_PATH = "Data/nba-2026-UTC.csv"


def create_todays_games_data(games, df, odds, schedule_df, today):
    # Keep the existing five-value interface for analysis scripts.
    return _build_prediction_batch(games, df, odds, schedule_df, today)[1:]


def _build_prediction_batch(games, df, odds, schedule_df, today):
    snapshot = TeamSnapshot(df)
    rest = ScheduleRest(schedule_df, today)
    accepted_games = []
    match_data = []
    todays_games_uo = []
    home_team_odds = []
    away_team_odds = []

    for game in games:
        home_team, away_team = game
        matchup = snapshot.matchup(home_team, away_team)
        if matchup is None:
            continue
        home_team_series, away_team_series = matchup
        if odds:
            game_key = f"{home_team}:{away_team}"
            game_odds = odds[game_key]
            todays_games_uo.append(game_odds['under_over_odds'])
            home_team_odds.append(game_odds[home_team]['money_line_odds'])
            away_team_odds.append(game_odds[away_team]['money_line_odds'])
        else:
            todays_games_uo.append(input(home_team + ' vs ' + away_team + ': '))
            home_team_odds.append(input(home_team + ' odds: '))
            away_team_odds.append(input(away_team + ' odds: '))

        home_rest, away_rest = rest.for_matchup(home_team, away_team)
        stats = pd.concat([home_team_series, away_team_series])
        stats['Days-Rest-Home'] = home_rest
        stats['Days-Rest-Away'] = away_rest
        match_data.append(stats)
        accepted_games.append(game)

    if match_data:
        games_data_frame = pd.concat(match_data, ignore_index=True, axis=1).T
        frame_ml = games_data_frame.drop(columns=['TEAM_ID', 'TEAM_NAME'])
    else:
        feature_columns = df.columns.drop(['TEAM_ID', 'TEAM_NAME'], errors='ignore').tolist()
        frame_ml = pd.DataFrame(columns=feature_columns * 2 + ['Days-Rest-Home', 'Days-Rest-Away'])
    data = frame_ml.values.astype(float)
    return accepted_games, data, todays_games_uo, frame_ml, home_team_odds, away_team_odds


def load_schedule(path=None):
    # Open a local file explicitly; pandas also accepts URLs as paths.
    with open(SCHEDULE_PATH if path is None else path, 'rb') as source:
        schedule = pd.read_csv(source)
    if 'Date' in schedule:
        dates = schedule['Date'].astype('string').str.strip()
        bundled = pd.to_datetime(dates, format='%d/%m/%Y %H:%M', utc=True, errors='coerce')
        zoned = dates.str.match(r'^\d{4}-\d{2}-\d{2}[T ].+(?:Z|[+-]\d{2}:?\d{2})$', na=False)
        iso = pd.to_datetime(dates.where(zoned), format='ISO8601', utc=True, errors='coerce')
        schedule['Date'] = bundled.fillna(iso)
    return schedule


def resolve_games(odds, sportsbook, *, quiet=False):
    if odds:
        games = create_todays_games_from_odds(odds)
        if len(games) == 0:
            print("No games found.")
            return None, None
        game_key = f"{games[0][0]}:{games[0][1]}"
        if game_key not in odds:
            print(game_key)
            print(
                Fore.RED,
                "--------------Games list not up to date for todays games!!! Scraping disabled until list is updated.--------------",
            )
            print(Style.RESET_ALL)
            return games, None
        if quiet:
            return games, odds
        print(f"------------------{sportsbook} odds data------------------")
        for game_key in odds.keys():
            home_team, away_team = game_key.split(":")
            print(
                f"{away_team} ({odds[game_key][away_team]['money_line_odds']}) @ "
                f"{home_team} ({odds[game_key][home_team]['money_line_odds']})"
            )
        return games, odds

    games_json = get_todays_games_json(TODAYS_GAMES_URL)
    return create_todays_games(games_json), None


def run_models(data, normalized_data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, args):
    structured = getattr(args, 'json', False)
    models = {}
    for enabled, key, runner, inputs, banner in (
        (args.xgb, 'xgboost', XGBoost_Runner.xgb_runner, data, "---------------XGBoost Model Predictions---------------"),
        (args.nn, 'nn', NN_Runner.nn_runner, normalized_data, "------------Neural Network Model Predictions-----------"),
    ):
        if not enabled:
            continue
        params = (inputs, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, args.kc)
        if structured:
            models[key] = runner(*params, structured=True) if games else []
        else:
            print(banner)
            runner(*params)
            print("-------------------------------------------------------")
    return models


def main(args):
    if not getattr(args, 'json', False):
        return _predict(args)
    if not args.odds:
        print("Cannot predict: --json requires automated sportsbook odds (-odds).", file=sys.stderr)
        return 1
    if not (args.A or args.xgb or args.nn):
        print("Cannot predict: --json requires -xgb, -nn, or -A.", file=sys.stderr)
        return 1
    # Third-party progress output must not share stdout with the response.
    try:
        with redirect_stdout(sys.stderr):
            result = _predict(args)
        if result == 1:
            return 1
        payload = json.dumps({'version': 1, 'models': result}, allow_nan=False)
    except (KeyError, ValueError) as exc:
        print(f"Cannot predict: {exc}", file=sys.stderr)
        return 1
    print(payload)


def _predict(args):
    structured = getattr(args, 'json', False)
    odds = None
    if args.odds:
        odds = SbrOddsProvider(sportsbook=args.odds).get_odds()
    if structured and not odds:
        print(f"Cannot predict: no automated odds available for {args.odds}.", file=sys.stderr)
        return 1
    games, odds = resolve_games(odds, args.odds, quiet=True) if structured else resolve_games(odds, args.odds)
    if structured and not odds:
        print(f"Cannot predict: no usable automated odds available for {args.odds}.", file=sys.stderr)
        return 1
    if games is None:
        return

    stats_json = get_json_data(DATA_URL)
    df = to_data_frame(stats_json)
    schedule_path = getattr(args, 'schedule', None)
    try:
        schedule_df = load_schedule() if schedule_path is None else load_schedule(schedule_path)
    except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        path = SCHEDULE_PATH if schedule_path is None else schedule_path
        print(
            f"Cannot predict: cannot read verified schedule data from {path}. "
            "Supply a readable CSV with --schedule PATH.",
            file=sys.stderr,
        )
        return 1
    today = datetime.now(timezone.utc)
    accepted_games, data, todays_games_uo, frame_ml, home_team_odds, away_team_odds = _build_prediction_batch(
        games, df, odds, schedule_df, today
    )
    if not accepted_games and not structured:
        print("No games with usable team stats.")
        return

    if structured:
        for (home, away), total in zip(accepted_games, todays_games_uo, strict=True):
            if total is None or not isfinite(float(total)):
                print(f"Cannot predict: no automated total available for {home} vs {away}.", file=sys.stderr)
                return 1

    if args.A or args.xgb or args.nn:
        missing_rest = frame_ml[['Days-Rest-Home', 'Days-Rest-Away']].isna().any(axis=1)
        unavailable = [f'{home} vs {away}' for (home, away), missing in zip(accepted_games, missing_rest) if missing]
        if unavailable:
            print(
                f"Cannot predict: verified rest unavailable for {', '.join(unavailable)}. "
                "Supply verified schedule data with --schedule PATH.",
                file=sys.stderr,
            )
            return 1

    if args.A:
        args.xgb = True
        args.nn = True

    normalized_data = tf.keras.utils.normalize(data, axis=1) if args.nn and accepted_games else None
    result = run_models(
        data,
        normalized_data,
        todays_games_uo,
        frame_ml,
        accepted_games,
        home_team_odds,
        away_team_odds,
        args,
    )
    if structured:
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Model to Run',
        epilog='Predictions require verified completed-game history for every accepted matchup.',
    )
    parser.add_argument('-xgb', action='store_true', help='Run with XGBoost Model')
    parser.add_argument('-nn', action='store_true', help='Run with Neural Network Model')
    parser.add_argument('-A', action='store_true', help='Run all Models')
    parser.add_argument('-odds', help='Sportsbook to fetch from. (fanduel, draftkings, betmgm, pointsbet, caesars, wynn, bet_rivers_ny')
    parser.add_argument('-kc', action='store_true', help='Calculates percentage of bankroll to bet based on model edge')
    parser.add_argument('--schedule', metavar='PATH', help='Local CSV with verified completed-game history')
    parser.add_argument('--json', action='store_true', help='Emit one JSON v1 result; requires a model and automated -odds')
    args = parser.parse_args()
    sys.exit(main(args))
