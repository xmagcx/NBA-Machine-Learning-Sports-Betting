import io
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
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
        schedule = pd.DataFrame(columns=["Home Team", "Away Team", "Date"])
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
        self.assertEqual(data.tolist(), [[1.0, 2.0, 7.0, 7.0]])

    def _run_main(self, games, odds, stats, expected_games):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(stdout), redirect_stderr(stderr),
            patch.object(main, "resolve_games", return_value=(games, odds)),
            patch.object(main, "get_json_data"),
            patch.object(main, "to_data_frame", return_value=stats),
            patch.object(main, "load_schedule", return_value=pd.DataFrame(columns=["Home Team", "Away Team", "Date"])),
            patch("builtins.input") as prompt,
            patch.object(main.tf.keras.utils, "normalize", return_value="normalized") as normalize,
            patch.object(main.XGBoost_Runner, "xgb_runner") as xgb,
            patch.object(main.NN_Runner, "nn_runner") as nn,
        ):
            result = main.main(Namespace(odds=None, A=True, xgb=False, nn=False, kc=True))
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
            rows = [[3, 13, 2, 12, 7, 7], [2, 12, 1, 11, 7, 7]]
            self.assertEqual(frame.values.tolist(), rows)
            if runner is xgb:
                self.assertEqual(data.tolist(), rows)
            else:
                self.assertEqual(data, "normalized")
        normalize.assert_called_once()
        self.assertIs(normalize.call_args.args[0], xgb.call_args.args[0])
        self.assertEqual(normalize.call_args.kwargs, {"axis": 1})
