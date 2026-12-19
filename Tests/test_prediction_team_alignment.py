import io
import runpy
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import main


class TestPredictionTeamAlignment(unittest.TestCase):
    def test_cli_keeps_only_games_with_two_unique_team_ids_in_input_order(self):
        games = [
            ("Phoenix Suns", "Boston Celtics"),  # Missing ID despite a matching name.
            ("LA Clippers", "Boston Celtics"),
            ("Miami Heat", "Boston Celtics"),  # Duplicate ID.
            ("Boston Celtics", "Atlanta Hawks"),
        ]
        odds = {
            f"{home}:{away}": {
                "under_over_odds": 210 + i,
                home: {"money_line_odds": -101 - i},
                away: {"money_line_odds": 101 + i},
            }
            for i, (home, away) in enumerate(games)
        }
        stats = pd.DataFrame([
            (1610612738, "Boston Celtics", 2, 12),
            (1610612748, "Miami Heat", 6, 16),
            ("1610612746", "Los Angeles Clippers", 3, 13),
            (1610612737, "Atlanta Hawks", 1, 11),
            (1610612748, "Miami Heat", 7, 17),
            (None, "Phoenix Suns", 5, 15),
        ], columns=["TEAM_ID", "TEAM_NAME", "PTS", "AST"])
        self._run_main(games, odds, stats, expected_games=[games[1], games[3]])

    def test_cli_does_not_prompt_or_run_models_without_usable_ids(self):
        games = [("Boston Celtics", "Atlanta Hawks")]
        stats = pd.DataFrame({"TEAM_NAME": list(games[0]), "PTS": [2, 1]})
        self._run_main(games, None, stats, expected_games=[])

    def test_manual_odds_keep_prompt_order_and_five_value_data_interface(self):
        stats = pd.DataFrame([
            (1610612737, "Atlanta Hawks", 1),
            (1610612738, "Boston Celtics", 2),
        ], columns=["TEAM_ID", "TEAM_NAME", "PTS"])
        schedule = pd.DataFrame([
            ("Atlanta Hawks", "Boston Celtics", "2025-01-02T01:00Z", "Scheduled", None),
            ("Atlanta Hawks", "Miami Heat", "2024-12-31T02:00Z", "Final", "2024-12-31T04:00Z"),
            ("Boston Celtics", "Miami Heat", "2025-01-01T01:00Z", "Final", "2025-01-01T03:00Z"),
        ], columns=["Home Team", "Away Team", "Date", "Status", "Completed UTC"])
        schedule["Date"] = pd.to_datetime(schedule["Date"]).dt.tz_localize(None)
        with patch("builtins.input", side_effect=["210.5", "-110", "+100"]) as prompt:
            data, totals, frame, home_odds, away_odds = main.create_todays_games_data(
                [("Atlanta Hawks", "Boston Celtics")], stats, None, schedule, datetime(2025, 1, 1)
            )
        self.assertEqual([call.args[0] for call in prompt.call_args_list], [
            "Atlanta Hawks vs Boston Celtics: ", "Atlanta Hawks odds: ", "Boston Celtics odds: ",
        ])
        self.assertEqual(totals, ["210.5"])
        self.assertEqual(home_odds, ["-110"])
        self.assertEqual(away_odds, ["+100"])
        self.assertEqual(frame.columns.tolist(), ["PTS", "PTS", "Days-Rest-Home", "Days-Rest-Away"])
        self.assertEqual(data.tolist(), [[1.0, 2.0, 2.0, 1.0]])

    def test_unverified_rest_stops_cli_before_normalization_or_models(self):
        games = [("Atlanta Hawks", "Boston Celtics")]
        stats = pd.DataFrame([
            (1610612737, "Atlanta Hawks", 1), (1610612738, "Boston Celtics", 2),
        ], columns=["TEAM_ID", "TEAM_NAME", "PTS"])
        odds = {"Atlanta Hawks:Boston Celtics": {
            "under_over_odds": 210,
            "Atlanta Hawks": {"money_line_odds": -110},
            "Boston Celtics": {"money_line_odds": 100},
        }}
        self._run_main(games, odds, stats, expected_games=games, missing_rest=True)

    def test_cli_schedule_option_loads_local_csv_for_both_models(self):
        day = pd.Timestamp.now(tz="America/New_York").date()

        def tipoff(days_ago):
            return datetime.combine(day - timedelta(days=days_ago), datetime.min.time(), timezone.utc).replace(hour=20)

        home, away = "Atlanta Hawks", "Boston Celtics"
        stats = pd.DataFrame([
            (1610612737, home, 1), (1610612738, away, 2),
        ], columns=["TEAM_ID", "TEAM_NAME", "PTS"])
        odds = {f"{home}:{away}": {
            "under_over_odds": 210,
            home: {"money_line_odds": -110}, away: {"money_line_odds": 100},
        }}
        banners = (
            "------------------fanduel odds data------------------\n"
            "Boston Celtics (100) @ Atlanta Hawks (-110)\n"
        )
        for date_format in ("%Y-%m-%dT%H:%MZ", "%d/%m/%Y %H:%M", None, "missing file"):
            with self.subTest(date_format=date_format), TemporaryDirectory() as scratch:
                path = Path(scratch) / "verified schedule.csv"
                if date_format != "missing file":
                    fixture = pd.DataFrame([
                        (home, away, tipoff(0), "Scheduled", None, None),
                        ("Miami Heat", home, tipoff(1), "Final", (tipoff(1) + timedelta(hours=2)).isoformat(), "120 - 100"),
                        (away, "Miami Heat", tipoff(2), "Final", (tipoff(2) + timedelta(hours=2)).isoformat(), "115 - 110"),
                    ], columns=["Home Team", "Away Team", "Date", "Status", "Completed UTC", "Result"])
                    fixture["Date"] = fixture["Date"].dt.strftime(date_format or "%Y-%m-%dT%H:%MZ")
                    if date_format is None:
                        fixture = fixture.drop(columns=["Status", "Completed UTC"])
                    fixture.to_csv(path, index=False)
                original = path.read_bytes() if path.exists() else None
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    redirect_stdout(stdout), redirect_stderr(stderr),
                    patch("sys.argv", ["main.py", "-A", "-odds", "fanduel", "--schedule", str(path)]),
                    patch.object(main.SbrOddsProvider, "get_odds", return_value=odds) as get_odds,
                    patch("src.Utils.tools.get_json_data"),
                    patch("src.Utils.tools.get_todays_games_json", side_effect=AssertionError("unexpected scoreboard call")),
                    patch("src.Utils.tools.to_data_frame", return_value=stats),
                    patch("builtins.input") as prompt,
                    patch.object(main.tf.keras.utils, "normalize", return_value="normalized") as normalize,
                    patch.object(main.XGBoost_Runner, "xgb_runner") as xgb,
                    patch.object(main.NN_Runner, "nn_runner") as nn,
                    self.assertRaises(SystemExit) as exit_context,
                ):
                    runpy.run_module("main", run_name="__main__")
                prompt.assert_not_called()
                self.assertEqual(path.read_bytes() if path.exists() else None, original)
                if date_format is None or date_format == "missing file":
                    self.assertEqual(exit_context.exception.code, 1)
                    self.assertEqual(stdout.getvalue(), banners)
                    message = (
                        f"Cannot predict: cannot read verified schedule data from {path}. "
                        "Supply a readable CSV with --schedule PATH.\n"
                        if date_format == "missing file" else
                        f"Cannot predict: verified rest unavailable for {home} vs {away}. "
                        "Supply verified schedule data with --schedule PATH.\n"
                    )
                    self.assertEqual(stderr.getvalue(), message)
                    normalize.assert_not_called()
                    xgb.assert_not_called()
                    nn.assert_not_called()
                    continue
                self.assertIn(exit_context.exception.code, (None, 0))
                self.assertEqual(stdout.getvalue(), banners + (
                    "---------------XGBoost Model Predictions---------------\n"
                    "-------------------------------------------------------\n"
                    "------------Neural Network Model Predictions-----------\n"
                    "-------------------------------------------------------\n"
                ))
                self.assertEqual(stderr.getvalue(), "")
                get_odds.assert_called_once()
                normalize.assert_called_once()
                for runner in (xgb, nn):
                    runner.assert_called_once()
                    data, totals, frame, games, home_odds, away_odds, kelly = runner.call_args.args
                    self.assertEqual((totals, games, home_odds, away_odds, kelly), ([210], [[home, away]], [-110], [100], False))
                    self.assertEqual(frame.columns.tolist(), ["PTS", "PTS", "Days-Rest-Home", "Days-Rest-Away"])
                    self.assertEqual(frame.values.tolist(), [[1, 2, 1, 2]])
                    self.assertEqual(data.tolist() if runner is xgb else data, [[1, 2, 1, 2]] if runner is xgb else "normalized")

    def _run_main(self, games, odds, stats, expected_games, missing_rest=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        schedule = pd.DataFrame([
            ("Los Angeles Clippers", "Boston Celtics", "2025-01-02T01:00Z", "Scheduled", None),
            ("Boston Celtics", "Atlanta Hawks", "2025-01-02T02:00Z", "Scheduled", None),
            ("Los Angeles Clippers", "Miami Heat", "2024-12-31T02:00Z", "Final", "2024-12-31T04:00Z"),
            ("Boston Celtics", "Miami Heat", "2025-01-01T01:00Z", "Final", "2025-01-01T03:00Z"),
            ("Atlanta Hawks", "Phoenix Suns", "2024-12-31T01:00Z", "Final", "2024-12-31T03:00Z"),
        ], columns=["Home Team", "Away Team", "Date", "Status", "Completed UTC"])
        # The two accepted games are deliberately synthetic. The earlier one must
        # be verified before it can establish Boston's rest for the later one.
        schedule.loc[0, ["Status", "Completed UTC"]] = ["Final", "2025-01-02T01:30Z"]
        if missing_rest:
            schedule = schedule.drop(columns=["Status", "Completed UTC"])
            schedule.loc[len(schedule)] = [*games[0], "2025-01-02T02:00Z"]
        schedule["Date"] = pd.to_datetime(schedule["Date"], utc=True)
        with (
            redirect_stdout(stdout), redirect_stderr(stderr),
            patch.object(main, "resolve_games", return_value=(games, odds)),
            patch.object(main, "get_json_data"),
            patch.object(main, "to_data_frame", return_value=stats),
            patch.object(main, "load_schedule", return_value=schedule),
            patch.object(main, "datetime", wraps=datetime) as clock,
            patch("builtins.input") as prompt,
            patch.object(main.tf.keras.utils, "normalize", return_value="normalized") as normalize,
            patch.object(main.XGBoost_Runner, "xgb_runner") as xgb,
            patch.object(main.NN_Runner, "nn_runner") as nn,
        ):
            clock.now.return_value = clock.today.return_value = datetime.fromisoformat("2025-01-02T01:45+00:00")
            result = main.main(Namespace(odds=None, A=True, xgb=False, nn=False, kc=True))
        if missing_rest:
            self.assertEqual(result, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(stderr.getvalue(), (
                "Cannot predict: verified rest unavailable for Atlanta Hawks vs Boston Celtics. "
                "Supply verified schedule data with --schedule PATH.\n"
            ))
            prompt.assert_not_called()
            normalize.assert_not_called()
            xgb.assert_not_called()
            nn.assert_not_called()
            return
        self.assertIsNone(result)
        self.assertEqual(stderr.getvalue(), "")
        prompt.assert_not_called()
        if not expected_games:
            self.assertEqual(stdout.getvalue(), "No games with usable team stats.\n")
            normalize.assert_not_called()
            xgb.assert_not_called()
            nn.assert_not_called()
            return
        self.assertEqual(stdout.getvalue(), (
            "---------------XGBoost Model Predictions---------------\n"
            "-------------------------------------------------------\n"
            "------------Neural Network Model Predictions-----------\n"
            "-------------------------------------------------------\n"
        ))
        for runner in (xgb, nn):
            runner.assert_called_once()
            data, totals, frame, accepted, home_odds, away_odds, kelly = runner.call_args.args
            self.assertEqual(accepted, expected_games)
            self.assertEqual(totals, [211, 213])
            self.assertEqual(home_odds, [-102, -104])
            self.assertEqual(away_odds, [102, 104])
            self.assertIs(kelly, True)
            self.assertEqual(frame.columns.tolist(), ["PTS", "AST", "PTS", "AST", "Days-Rest-Home", "Days-Rest-Away"])
            rows = [[3, 13, 2, 12, 2, 1], [2, 12, 1, 11, 0, 2]]
            self.assertEqual(frame.values.tolist(), rows)
            if runner is xgb:
                self.assertEqual(data.tolist(), rows)
            else:
                self.assertEqual(data, "normalized")
        normalize.assert_called_once()
        self.assertIs(normalize.call_args.args[0], xgb.call_args.args[0])
        self.assertEqual(normalize.call_args.kwargs, {"axis": 1})
