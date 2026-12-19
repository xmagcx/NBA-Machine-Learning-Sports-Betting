import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import date, datetime, timedelta
from os.path import lexists
from pathlib import Path

import numpy as np
import pandas as pd
import toml

BASE_DIR = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and not __package__:
    # Direct script execution puts src/Process-Data, not the checkout, on sys.path.
    sys.path.insert(0, str(BASE_DIR))

from src.Utils.Team_Identity import TeamSnapshot

CONFIG_PATH = BASE_DIR / "config.toml"
ODDS_DB_PATH = BASE_DIR / "Data" / "OddsData.sqlite"
TEAMS_DB_PATH = BASE_DIR / "Data" / "TeamData.sqlite"
OUTPUT_DB_PATH = BASE_DIR / "Data" / "dataset.sqlite"
OUTPUT_TABLE = "dataset_2012-26"


def table_exists(con, table_name):
    cursor = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    return cursor.fetchone() is not None


def normalize_date(value):
    if isinstance(value, datetime):
        return value.date().isoformat()
    if hasattr(value, "date"):
        try:
            return value.date().isoformat()
        except Exception:
            pass
    return str(value)


def fetch_team_table(teams_con, date_str):
    if not table_exists(teams_con, date_str):
        return None
    return pd.read_sql_query(f'SELECT * FROM "{date_str}"', teams_con)


def build_game_features(team_df, home_team, away_team, season_key):
    matchup = TeamSnapshot(team_df).matchup(home_team, away_team, season_key)
    if matchup is None:
        return None

    home_team_series, away_team_series = matchup
    return pd.concat([home_team_series, away_team_series.add_suffix(".1")])


def select_odds_table(odds_con, season_key):
    candidates = [
        f"odds_{season_key}_new",
        f"odds_{season_key}",
        f"{season_key}_new",
        f"{season_key}",
    ]
    for table_name in candidates:
        if table_exists(odds_con, table_name):
            return table_name
    return None


def main(output_db=None):
    if output_db is not None:
        output_db = Path(output_db)
        if lexists(output_db) or output_db.resolve() == OUTPUT_DB_PATH.resolve():
            raise FileExistsError(output_db)

    config = toml.load(CONFIG_PATH)

    scores = []
    win_margin = []
    ou_values = []
    ou_cover = []
    games = []
    days_rest_away = []
    days_rest_home = []

    with (
        closing(sqlite3.connect(ODDS_DB_PATH)) as odds_con, odds_con,
        closing(sqlite3.connect(TEAMS_DB_PATH)) as teams_con, teams_con,
    ):
        for season_key in config["create-games"].keys():
            print(season_key)
            odds_table = select_odds_table(odds_con, season_key)
            if not odds_table:
                print(f"Missing odds tables for {season_key}.")
                continue

            odds_df = pd.read_sql_query(f'SELECT * FROM "{odds_table}"', odds_con)
            if odds_df.empty:
                print(f"No odds data for {season_key}.")
                continue

            first_game = len(games)
            invalid_date = missing_snapshot = unusable_snapshot = 0

            for row in odds_df.itertuples(index=False):
                try:
                    game_date = date.fromisoformat(normalize_date(row.Date))
                    snapshot_date = game_date - timedelta(days=1)
                except (ValueError, OverflowError):
                    invalid_date += 1
                    continue

                team_df = fetch_team_table(teams_con, snapshot_date.isoformat())
                if team_df is None:
                    missing_snapshot += 1
                    continue

                game = build_game_features(team_df, row.Home, row.Away, season_key)
                if game is None:
                    unusable_snapshot += 1
                    continue

                # Snapshot dates describe the feature cutoff, not the game.
                for field in ("Date", "Date.1"):
                    if field in game.index:
                        game[field] = game_date.isoformat()

                scores.append(row.Points)
                ou_values.append(row.OU)
                days_rest_home.append(row.Days_Rest_Home)
                days_rest_away.append(row.Days_Rest_Away)
                win_margin.append(1 if row.Win_Margin > 0 else 0)

                if row.Points < row.OU:
                    ou_cover.append(0)
                elif row.Points > row.OU:
                    ou_cover.append(1)
                else:
                    ou_cover.append(2)

                games.append(game)

            joined = len(games) - first_game
            print(
                f"Historical join {season_key}: odds={len(odds_df)}, joined={joined}, "
                f"excluded={len(odds_df) - joined} (invalid game date={invalid_date}, "
                f"missing prior-day snapshot={missing_snapshot}, "
                f"unusable prior-day snapshot={unusable_snapshot})."
            )

    if not games:
        print("No game rows produced. Check odds and team tables.")
        return

    season = pd.concat(games, ignore_index=True, axis=1).T
    frame = season.drop(columns=["TEAM_ID", "TEAM_ID.1"], errors="ignore")
    frame["Score"] = np.asarray(scores)
    frame["Home-Team-Win"] = np.asarray(win_margin)
    frame["OU"] = np.asarray(ou_values)
    frame["OU-Cover"] = np.asarray(ou_cover)
    frame["Days-Rest-Home"] = np.asarray(days_rest_home)
    frame["Days-Rest-Away"] = np.asarray(days_rest_away)

    for field in frame.columns.values:
        if "TEAM_" in field or "Date" in field:
            continue
        frame[field] = frame[field].astype(float)

    if output_db is None:
        output_con = sqlite3.connect(OUTPUT_DB_PATH)
        if_exists = "replace"
    else:
        # Reserve the path exclusively in case it appeared during the build.
        with output_db.open("xb"):
            pass
        output_con = sqlite3.connect(f"{output_db.absolute().as_uri()}?mode=rw", uri=True)
        if_exists = "fail"

    with closing(output_con) as con, con:
        frame.to_sql(OUTPUT_TABLE, con, if_exists=if_exists, index=False)


def cli():
    parser = argparse.ArgumentParser(description="Build the retrospective pregame dataset.")
    parser.add_argument(
        "--output-db", metavar="PATH", type=Path,
        help="Write to a new SQLite file; existing paths are refused (default: replace the dataset table in Data/dataset.sqlite).",
    )
    args = parser.parse_args()
    if args.output_db is None:
        main()
    else:
        try:
            main(args.output_db)
        except FileExistsError:
            parser.error(f"output database already exists: {args.output_db}")


if __name__ == "__main__":
    cli()
