import io
import json
import os
import runpy
import subprocess
import sys
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import main
from Flask import app as web


GAME = {
    'home_team': 'Boston Celtics', 'away_team': 'Atlanta Hawks', 'winner': 'away',
    'home_confidence': 30.0, 'away_confidence': 70.0,
    'home_team_odds': None, 'away_team_odds': 100,
    'home_team_ev': None, 'away_team_ev': 40.0,
    'ou_pick': 'PUSH', 'ou_value': 220.0, 'ou_confidence': 70.0,
}


class PredictionJSONTests(unittest.TestCase):
    def setUp(self):
        self.out = self.enterContext(redirect_stdout(io.StringIO()))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))
        self.prompt = self.enterContext(patch('builtins.input', side_effect=AssertionError('unexpected prompt')))
        self.provider = self.enterContext(patch.object(main, 'SbrOddsProvider'))
        self.stats = self.enterContext(patch.object(main, 'get_json_data'))
        self.enterContext(patch.object(main, 'get_todays_games_json', side_effect=AssertionError('unexpected scoreboard')))
        self.args = Namespace(json=True, A=True, nn=False, xgb=False, odds='fanduel', kc=False, schedule=None)

    def test_requires_automated_odds(self):
        with patch.object(sys, 'argv', ['main.py', '--json', '-xgb']), self.assertRaises(SystemExit) as exit_context:
            runpy.run_module('main', run_name='__main__')
        self.assertEqual(exit_context.exception.code, 1)
        self.assertEqual(self.out.getvalue(), '')
        self.assertEqual(self.err.getvalue(), 'Cannot predict: --json requires automated sportsbook odds (-odds).\n')
        self.provider.assert_not_called()
        self.stats.assert_not_called()
        self.prompt.assert_not_called()

    def test_no_automated_odds_does_not_fall_back_to_scoreboard(self):
        self.provider.return_value.get_odds.return_value = {}
        self.assertEqual(main.main(self.args), 1)
        self.assertEqual(self.out.getvalue(), '')
        self.assertEqual(self.err.getvalue(), 'Cannot predict: no automated odds available for fanduel.\n')
        self.stats.assert_not_called()
        self.prompt.assert_not_called()

    def test_missing_automated_total_fails_before_inference(self):
        home, away = GAME['home_team'], GAME['away_team']
        self.provider.return_value.get_odds.return_value = {f'{home}:{away}': {}}
        with (patch.object(main, 'to_data_frame'), patch.object(main, 'load_schedule'),
              patch.object(main, '_build_prediction_batch', return_value=([[home, away]], None, [None], None, [None], [None])),
              patch.object(main.XGBoost_Runner, 'xgb_runner') as xgb,
              patch.object(main.NN_Runner, 'nn_runner') as nn):
            self.assertEqual(main.main(self.args), 1)
        self.assertEqual(self.out.getvalue(), '')
        self.assertEqual(self.err.getvalue(), f'Cannot predict: no automated total available for {home} vs {away}.\n')
        xgb.assert_not_called()
        nn.assert_not_called()
        self.prompt.assert_not_called()

    def test_both_runners_share_structured_pick_and_suppress_stdout_noise(self):
        home, away = GAME['home_team'], GAME['away_team']
        self.provider.return_value.get_odds.return_value = {f'{home}:{away}': {
            home: {'money_line_odds': None}, away: {'money_line_odds': 100}, 'under_over_odds': 220,
        }}
        frame = pd.DataFrame([[1., 2.]], columns=['Days-Rest-Home', 'Days-Rest-Away'])
        batch = ([[home, away]], frame.values, [220], frame, [None], [100])
        ml = np.array([[.7, .3]])
        ou = np.array([[.1, .2, .7]])

        def predict(values):
            print('model progress')
            return values

        xgb = main.XGBoost_Runner
        nn = main.NN_Runner
        with (patch.object(main, 'to_data_frame'), patch.object(main, 'load_schedule'),
              patch.object(main, '_build_prediction_batch', return_value=batch),
              patch.object(xgb, 'live_feature_frames', return_value=(frame, frame)),
              patch.object(xgb, '_load_models'), patch.object(xgb, 'model_columns', return_value=list(frame)),
              patch.object(xgb, '_predict_probs', side_effect=lambda model, frames, calibrator: next(probs)),
              patch.object(nn, 'live_frames', return_value=(frame, frame)),
              patch.object(nn, '_select_model', side_effect=lambda kind, *args: (
                  SimpleNamespace(predict=lambda row, **kw: predict(ml if kind == 'ML' else ou)), frame.values, [],
              ))):
            for label, values in [('PUSH', [.1, .2, .7]), ('UNDER', [.7, .3]), ('OVER', [.2, .7, .1])]:
                with self.subTest(label=label):
                    ou = np.array([values])
                    probs = iter([ml, ou])
                    expected = GAME | {'ou_pick': label}
                    self.assertIn(main.main(self.args), (None, 0), self.err.getvalue())
                    self.assertEqual(json.loads(self.out.getvalue()), {
                        'version': 1, 'models': {'xgboost': [expected], 'nn': [expected]},
                    })
                    self.assertEqual(self.err.getvalue(), 'model progress\nmodel progress\n')
                    self.out.seek(0)
                    self.out.truncate()
                    self.err.seek(0)
                    self.err.truncate()
                    probs = iter([ml, ou])
                    xgb.xgb_runner(None, [220], frame, [[home, away]], [None], [100], False)
                    nn.nn_runner(None, [220], frame, [[home, away]], [None], [100], False)
                    lines = self.out.getvalue().splitlines()
                    picks = [line for line in lines if ' vs ' in line]
                    self.assertEqual(len(picks), 2)
                    self.assertTrue(all(f'{label} ' in line and '(70.0%)' in line for line in picks))
                    self.assertLess(picks[0].index(away), picks[0].index(home))
                    self.assertLess(picks[1].index(home), picks[1].index(away))
                    self.assertEqual(self.err.getvalue(), '')
                    self.out.seek(0)
                    self.out.truncate()
        self.prompt.assert_not_called()


class FlaskPredictionJSONTests(unittest.TestCase):
    def test_flask_preserves_sides_and_forwards_local_schedule(self):
        repo = Path(main.__file__).resolve().parent
        schedule = repo / 'verified fixture.csv'
        payload = {'version': 1, 'models': {'xgboost': [GAME]}}
        with (patch.dict(os.environ, {'NBA_SCHEDULE_PATH': str(schedule)}, clear=True),
              patch.object(web.subprocess, 'check_output', side_effect=AssertionError('legacy subprocess path')),
              patch.object(web.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps(payload))) as run):
            self.assertEqual(web.fetch_game_data('draftkings'), {'Atlanta Hawks:Boston Celtics': {k: v for k, v in GAME.items() if k != 'winner'}})
        run.assert_called_once_with(
            [sys.executable, str(repo / 'main.py'), '-xgb', '-odds=draftkings', '--json', '--schedule', str(schedule)],
            cwd=repo, timeout=60, stdin=subprocess.DEVNULL, capture_output=True, encoding='utf-8', check=True,
        )

    def test_failed_or_malformed_response_yields_no_predictions(self):
        for failure in (subprocess.CalledProcessError(1, []), subprocess.TimeoutExpired([], 60),
                        'unstructured text', '{"version":2}',
                        json.dumps({'version': 1, 'models': {'xgboost': [GAME, {}]}})):
            with (self.subTest(failure=failure), patch.dict(os.environ, {}, clear=True),
                  patch.object(web.subprocess, 'check_output', side_effect=AssertionError('legacy subprocess path')),
                  patch.object(web.subprocess, 'run', side_effect=failure if isinstance(failure, Exception) else None,
                               return_value=SimpleNamespace(stdout=failure)),
                  self.assertLogs(web.app.logger, level='WARNING') as logs):
                self.assertEqual(web.fetch_game_data(), {})
                self.assertEqual(logs.output, ['WARNING:Flask.app:Predictions unavailable for fanduel.'])
