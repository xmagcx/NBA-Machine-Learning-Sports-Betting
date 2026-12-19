import importlib.util
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

CREATE_GAMES_PATH = Path(__file__).resolve().parents[1] / "src" / "Process-Data" / "Create_Games.py"
SPEC = importlib.util.spec_from_file_location("create_games", CREATE_GAMES_PATH)
create_games = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(create_games)


class TestCreateGames(unittest.TestCase):

    def test_normalize_date(self):
        self.assertEqual(create_games.normalize_date("2025-01-02"), "2025-01-02")
        self.assertEqual(create_games.normalize_date(datetime(2025, 1, 2, 12, 0, 0)), "2025-01-02")

    def test_select_odds_table(self):
        with closing(sqlite3.connect(":memory:")) as con, con:
            con.execute('CREATE TABLE "odds_2024-25_new" (Date TEXT)')
            con.execute('CREATE TABLE "2023-24" (Date TEXT)')
            self.assertEqual(create_games.select_odds_table(con, "2024-25"), "odds_2024-25_new")
            self.assertEqual(create_games.select_odds_table(con, "2023-24"), "2023-24")
            self.assertIsNone(create_games.select_odds_table(con, "2022-23"))

    def test_fetch_team_table_missing(self):
        with closing(sqlite3.connect(":memory:")) as con, con:
            result = create_games.fetch_team_table(con, "2025-01-02")
        self.assertIsNone(result)

    def test_main_writes_dataset(self):
        accepted = {
            "Date": "2025-01-01",
            "Home": "Atlanta Hawks",
            "Away": "Boston Celtics",
            "OU": 210.5,
            "Points": 205.0,
            "Win_Margin": 5,
            "Days_Rest_Home": 2,
            "Days_Rest_Away": 4,
        }
        odds_rows = [
            {**accepted, "Date": "2025-01-03", "Points": 999},  # No Jan 2 snapshot.
            {**accepted, "Away": "Unknown"},
            accepted,
            {**accepted, "Date": None},
            {**accepted, "Date": "2025-01-05"},  # Jan 4 snapshot duplicates Boston.
            {**accepted, "Home": "Charlotte Bobcats"},  # Legacy alias is not current.
        ]
        team_df = pd.DataFrame([
            (1610612738, "Boston Celtics", 1),
            (1610612766, "Charlotte Hornets", 2),
            (1610612737, "Atlanta Hawks", 0),
        ], columns=["TEAM_ID", "TEAM_NAME", "STAT_A"])
        stdout, stderr = io.StringIO(), io.StringIO()

        with tempfile.TemporaryDirectory() as tmpdir:
            odds_path = Path(tmpdir) / "odds.sqlite"
            teams_path = Path(tmpdir) / "teams.sqlite"
            out_path = Path(tmpdir) / "out.sqlite"
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text(
                '[create-games."2024-25"]\n[create-games."2015-16"]\n[create-games."2023-24"]\n', encoding="utf-8"
            )
            with closing(sqlite3.connect(odds_path)) as con, con:
                pd.DataFrame(odds_rows).to_sql("2024-25", con, index=False)
                pd.DataFrame([{
                    **accepted, "Date": "2016-01-02", "Home": "Charlotte Bobcats",
                    "Away": "Atlanta Hawks", "Points": 211, "OU": 211, "Win_Margin": -1,
                    "Days_Rest_Home": 3, "Days_Rest_Away": 1,
                }]).to_sql("2015-16", con, index=False)
                pd.DataFrame([{**accepted, "Date": "2024-01-01"}]).to_sql("2023-24", con, index=False)
            with closing(sqlite3.connect(teams_path)) as con, con:
                for date, stats in (
                    ("2024-12-31", team_df),
                    ("2025-01-01", team_df.assign(STAT_A=999)),
                    ("2025-01-03", team_df.assign(STAT_A=999)),
                    ("2025-01-04", pd.concat([team_df, team_df.iloc[:1]])),
                    ("2016-01-01", team_df.iloc[::-1]),
                ):
                    stats.assign(Date=date).to_sql(date, con, index=False)

            with patch.multiple(
                create_games,
                CONFIG_PATH=config_path,
                ODDS_DB_PATH=odds_path,
                TEAMS_DB_PATH=teams_path,
                OUTPUT_DB_PATH=out_path,
                OUTPUT_TABLE="dataset_test",
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertIsNone(create_games.main())

            with closing(sqlite3.connect(out_path)) as con, con:
                df = pd.read_sql_query('SELECT * FROM "dataset_test"', con)

        self.assertEqual(df.columns.tolist(), [
            "TEAM_NAME", "STAT_A", "Date", "TEAM_NAME.1", "STAT_A.1", "Date.1",
            "Score", "Home-Team-Win", "OU", "OU-Cover", "Days-Rest-Home", "Days-Rest-Away",
        ])
        self.assertEqual(df.values.tolist(), [
            ["Atlanta Hawks", 0.0, "2025-01-01", "Boston Celtics", 1.0, "2025-01-01",
             205.0, 1.0, 210.5, 0.0, 2.0, 4.0],
            ["Charlotte Hornets", 2.0, "2016-01-02", "Atlanta Hawks", 0.0, "2016-01-02",
             211.0, 0.0, 211.0, 2.0, 3.0, 1.0],
        ])
        self.assertEqual(stdout.getvalue(), (
            "2024-25\n"
            "Historical join 2024-25: odds=6, joined=1, excluded=5 "
            "(invalid game date=1, missing prior-day snapshot=1, unusable prior-day snapshot=3).\n"
            "2015-16\n"
            "Historical join 2015-16: odds=1, joined=1, excluded=0 "
            "(invalid game date=0, missing prior-day snapshot=0, unusable prior-day snapshot=0).\n"
            "2023-24\n"
            "Historical join 2023-24: odds=1, joined=0, excluded=1 "
            "(invalid game date=0, missing prior-day snapshot=1, unusable prior-day snapshot=0).\n"
        ))
        self.assertEqual(stderr.getvalue(), "")
