import csv
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
import pandas as pd
import xgboost as xgb

from scripts import check_feature_alignment as checker
from src.Predict import XGBoost_Runner as runner


ROOT = Path(__file__).resolve().parents[1]
ML = ['GP', 'PTS', 'GP.1', 'PTS.1', 'Days-Rest-Home', 'Days-Rest-Away']
UO = [*ML[:-2], 'OU', *ML[-2:]]


def load_trainer(kind):
    name = f'XGBoost_Model_{kind}'
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / 'Train-Models' / f'{name}.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def make_booster(columns, nclasses, named=False):
    X = np.zeros((nclasses, len(columns)))
    matrix = xgb.DMatrix(X, label=np.arange(nclasses), feature_names=columns if named else None, nthread=1)
    return xgb.train({'objective': 'multi:softprob', 'num_class': nclasses, 'nthread': 1}, matrix, 1)


class TestXGBoostFeatureContract(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.multiple(runner, MODEL_DIR=self.root, xgb_ml=None, xgb_uo=None,
                                       xgb_ml_calibrator=None, xgb_uo_calibrator=None))

    def train(self, kind, columns):
        trainer = load_trainer(kind)
        count = trainer.NUM_CLASSES
        frame = pd.DataFrame({col: np.arange(24) + i for i, col in enumerate(columns)})
        frame.insert(0, 'index', np.arange(len(frame)))
        frame['TEAM_ID.1'] = 5
        frame['Date'] = pd.date_range('2025-01-01', periods=len(frame))
        frame[trainer.TARGET_COLUMN] = np.arange(len(frame)) % count
        params, _ = trainer.sample_params(np.random.default_rng(42), 42)
        params['nthread'] = 1
        default_dir = self.root / 'untouched-default'
        args = ['trainer', '--trials', '1', '--splits', '2', '--calibration', 'none', '--model-dir', str(self.root)]
        with patch.object(sys, 'argv', args), patch.object(trainer, 'load_dataset', return_value=frame), patch.object(
            trainer, 'MODEL_DIR', default_dir
        ), patch.object(trainer, 'sample_params', return_value=(params, 1)), redirect_stdout(io.StringIO()):
            trainer.main()
        self.assertFalse(default_dir.exists())
        return next(self.root.glob(f'*_{kind}_*.json'))

    def run_live(self, frame):
        runner.xgb_runner(np.zeros(frame.shape), [222.5], frame, [('Home', 'Away')], [110], [110], False)

    def test_cli_reads_explicit_database_without_writing_it(self):
        database = self.root / 'fresh # prior-day.sqlite'
        default = self.root / 'unused-default.sqlite'
        with closing(sqlite3.connect(database)) as con:
            pd.DataFrame(columns=['Date', *UO]).to_sql('fresh', con, index=False)
        before = database.read_bytes()
        for cli, expected, status in (
            (load_trainer('ML'), ['No rows found for dataset fresh.'], None),
            (load_trainer('UO'), ['No rows found for dataset fresh.'], None),
            (checker, ['Training columns ML: 6', 'Training columns OU: 7',
                       'NN ML model: not found', 'NN OU model: not found',
                       'XGB ML model: not found', 'XGB OU model: not found'], 0),
        ):
            args = ['cli', '--dataset', 'fresh', '--dataset-db', os.path.relpath(database)]
            with self.subTest(cli=cli.__name__), patch.object(sys, 'argv', args), patch.object(
                cli, 'DATASET_DB', default
            ), patch.object(cli, 'MODEL_DIR', self.root), patch.object(
                sqlite3, 'connect', wraps=sqlite3.connect
            ) as connect, redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(cli.main(), status)
                connect.assert_called_once_with(f'{database.as_uri()}?mode=ro', uri=True)
                self.assertEqual(stdout.getvalue().splitlines(), expected)
                self.assertEqual(stderr.getvalue(), '')
                self.assertEqual(database.read_bytes(), before)
                self.assertFalse(default.exists())

    def test_cli_rejects_missing_explicit_database_without_creating_it(self):
        missing = self.root / 'absent.sqlite'
        default = self.root / 'unused-default.sqlite'
        args = ['cli', '--dataset-db', str(missing)]
        for cli in (load_trainer('ML'), load_trainer('UO'), checker):
            with self.subTest(cli=cli.__name__), patch.object(sys, 'argv', args), patch.object(
                cli, 'DATASET_DB', default
            ), patch.object(cli, 'MODEL_DIR', self.root), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as failure:
                    cli.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertEqual(stdout.getvalue(), '')
                self.assertEqual(stderr.getvalue().splitlines()[-1],
                                 f'cli: error: Cannot read dataset database {missing}: unable to open database file')
                self.assertEqual(list(self.root.iterdir()), [])

    def test_trainers_keep_default_database_and_table(self):
        database = self.root / 'default.sqlite'
        with closing(sqlite3.connect(database)) as con:
            pd.DataFrame(columns=['Date', *UO]).to_sql('dataset_2012-26', con, index=False)
        for kind in ('ML', 'UO'):
            trainer = load_trainer(kind)
            with self.subTest(kind=kind), patch.object(sys, 'argv', ['trainer']), patch.object(
                trainer, 'DATASET_DB', database
            ), patch.object(trainer, 'MODEL_DIR', self.root), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                self.assertIsNone(trainer.main())
                self.assertEqual(stdout.getvalue(), 'No rows found for dataset dataset_2012-26.\n')
                self.assertEqual(stderr.getvalue(), '')
                self.assertEqual(list(self.root.iterdir()), [database])

    def test_trained_artifacts_align_live_home_away_and_rest(self):
        self.train('ML', ML)
        self.train('UO', UO)
        for columns in (ML, [*ML[:2], *ML[:2], *ML[-2:]]):
            with self.subTest(columns=columns), patch.object(runner, '_predict_probs', wraps=runner._predict_probs) as predict, redirect_stdout(io.StringIO()) as stdout:
                frame = pd.DataFrame([[10, 101, 20, 200, 3, 4]], columns=columns)
                self.run_live(frame)
                actual_ml, actual_uo = [call.args[1] for call in predict.call_args_list]
                self.assertEqual(list(actual_ml.columns), ML)
                self.assertEqual(list(actual_uo.columns), UO)
                self.assertEqual(actual_ml.iloc[0].tolist(), [10, 101, 20, 200, 3, 4])
                self.assertEqual(actual_uo.iloc[0].tolist(), [10, 101, 20, 200, 222.5, 3, 4])
                self.assertEqual(list(frame.columns), columns)
                self.assertEqual(len(stdout.getvalue().splitlines()), 4)
        for kind, model, columns in (('ML', runner.xgb_ml, ML), ('UO', runner.xgb_uo, UO)):
            self.assertEqual(json.loads(model.attr('nba_feature_contract')), {
                'version': 1, 'kind': kind, 'columns': columns,
            })

    def test_live_prefers_compatible_lower_ranked_artifacts(self):
        expected = {}
        for kind, columns, count in (('ML', ML, 2), ('UO', UO, 3)):
            for score, names, named, timestamp in ((10, columns, True, 100),
                                                    (90, columns, False, 100),
                                                    (95, columns[::-1], True, 200)):
                path = self.root / f'XGBoost_{score}%_{kind}.json'
                model = make_booster(names, count, named=named)
                if score == 10:
                    model.set_attr(nba_feature_contract=json.dumps({'version': 1, 'kind': kind, 'columns': columns}))
                    expected[kind] = model.attr('nba_feature_contract')
                model.save_model(path)
                os.utime(path, (timestamp, timestamp))
        before = {path: path.read_bytes() for path in self.root.glob('*.json')}
        frame = pd.DataFrame([[0] * len(ML)], columns=ML)
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            self.run_live(frame)
        self.assertEqual(len(stdout.getvalue().splitlines()), 4)
        for kind, model in (('ML', runner.xgb_ml), ('UO', runner.xgb_uo)):
            self.assertEqual(model.attr('nba_feature_contract'), expected[kind])
            self.assertIn(f'XGBoost_90%_{kind}.json: no stored feature order', stderr.getvalue())
            self.assertIn(f'XGBoost_95%_{kind}.json', stderr.getvalue())
            self.assertIn(f'XGBoost {kind} feature order mismatch', stderr.getvalue())
        self.assertEqual({path: path.read_bytes() for path in self.root.glob('*.json')}, before)

    def test_checker_reports_both_unverifiable_defaults_until_replacements_exist(self):
        dataset = self.root / 'dataset.sqlite'
        with closing(sqlite3.connect(dataset)) as con:
            pd.DataFrame(columns=UO).to_sql('fixture', con, index=False)
        directory = self.root / 'XGBoost_Models'
        directory.mkdir()
        for kind, columns, count in (('ML', ML, 2), ('UO', UO, 3)):
            legacy = make_booster(columns, count)
            legacy.set_attr(best_iteration='0', best_score='0.5')
            legacy.save_model(directory / f'XGBoost_99%_{kind}.json')
        args = ['checker', '--dataset', 'fixture']
        for code in (1, 0):
            if code == 0:
                for kind, columns, count in (('ML', ML, 2), ('UO', UO, 3)):
                    make_booster(columns, count, named=True).save_model(directory / f'XGBoost_10%_{kind}.json')
                    os.utime(directory / f'XGBoost_10%_{kind}.json', (100, 100))
            before = {path: path.read_bytes() for path in directory.glob('*.json')}
            with patch.object(sys, 'argv', args), patch.object(checker, 'DATASET_DB', dataset), patch.object(
                checker, 'MODEL_DIR', self.root
            ), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(checker.main(), code)
            self.assertEqual(stderr.getvalue(), '')
            for kind, label in (('ML', 'ML'), ('UO', 'OU')):
                self.assertIn(f'XGBoost_99%_{kind}.json: no stored feature order', stdout.getvalue())
                self.assertEqual(f'XGB {label} feature order: match' in stdout.getvalue(), code == 0)
            self.assertEqual({path: path.read_bytes() for path in directory.glob('*.json')}, before)

    def test_nameless_legacy_rejected_even_at_correct_width(self):
        path = self.root / 'legacy_ML.json'
        make_booster(ML, 2).save_model(path)
        before = path.read_bytes()
        with patch.object(runner, '_predict_probs') as predict, redirect_stdout(io.StringIO()) as stdout:
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, r'legacy_ML\.json.*no stored feature order.*Retrain'):
                    self.run_live(pd.DataFrame([[0] * len(ML)], columns=ML))
            predict.assert_not_called()
        self.assertEqual(stdout.getvalue(), '')
        self.assertEqual(path.read_bytes(), before)
        self.assertIsNone(runner.xgb_ml)

    def test_named_legacy_preserves_prediction_but_rejects_mismatched_order(self):
        make_booster(ML, 2, named=True).save_model(self.root / 'legacy_ML.json')
        make_booster(UO, 3, named=True).save_model(self.root / 'legacy_UO.json')
        frame = pd.DataFrame([[10, 101, 20, 200, 3, 4]], columns=ML)
        with redirect_stdout(io.StringIO()) as stdout:
            self.run_live(frame)
        self.assertIn('Home', stdout.getvalue())
        for bad in (frame[ML[::-1]], frame.set_axis(['GP', 'PTS', 'GP', 'GP', *ML[-2:]], axis=1)):
            with self.subTest(columns=list(bad.columns)), patch.object(runner, '_predict_probs') as predict, redirect_stdout(io.StringIO()) as stdout:
                with self.assertRaisesRegex(ValueError, r'feature (order mismatch|layout)'):
                    self.run_live(bad)
                predict.assert_not_called()
                self.assertEqual(stdout.getvalue(), '')

    def test_invalid_versioned_metadata_does_not_fall_back_to_native_names(self):
        named = make_booster(ML, 2, named=True)
        unnamed = make_booster(ML, 2)
        path = self.root / 'invalid_ML.json'
        good = {'version': 1, 'kind': 'ML', 'columns': ML}
        cases = (
            (named, '{', 'malformed feature contract JSON'),
            (named, json.dumps(dict(good, version=99)), 'invalid feature contract version'),
            (named, json.dumps(dict(good, kind='UO')), 'invalid feature contract version'),
            (named, json.dumps(dict(good, columns=ML[::-1])), 'feature contract order disagrees'),
            (unnamed, json.dumps(dict(good, columns=[*ML[:-1], ML[0]])), 'duplicate model features'),
            (unnamed, json.dumps(dict(good, columns=ML[:-1])), 'feature contract has 5 names for 6 features'),
        )
        with patch.object(runner, '_predict_probs') as predict, redirect_stdout(io.StringIO()) as stdout:
            for model, raw, diagnostic in cases:
                with self.subTest(raw=raw):
                    model.set_attr(nba_feature_contract=raw)
                    model.save_model(path)
                    with self.assertRaisesRegex(ValueError, rf'invalid_ML\.json.*{diagnostic}.*Retrain'):
                        self.run_live(pd.DataFrame([[0] * len(ML)], columns=ML))
            predict.assert_not_called()
        self.assertEqual(stdout.getvalue(), '')
        self.assertIsNone(runner.xgb_ml)

    def test_totals_order_mismatch_is_rejected_before_either_prediction(self):
        make_booster(ML, 2, named=True).save_model(self.root / 'legacy_ML.json')
        make_booster([*ML, 'OU'], 3, named=True).save_model(self.root / 'legacy_UO.json')
        with patch.object(runner, '_predict_probs') as predict, redirect_stdout(io.StringIO()) as stdout:
            with self.assertRaisesRegex(ValueError, "UO feature order mismatch at position 5: expected 'Days-Rest-Home', got 'OU'"):
                self.run_live(pd.DataFrame([[0] * len(ML)], columns=ML))
            predict.assert_not_called()
        self.assertEqual(stdout.getvalue(), '')

    def test_checker_xgb_only_skips_nn_and_enforces_xgb_order(self):
        dataset = self.root / 'fixture.sqlite'
        ml_path = self.root / 'moneyline.json'
        uo_path = self.root / 'totals.json'
        with closing(sqlite3.connect(dataset)) as con:
            pd.DataFrame(columns=UO).to_sql('fixture', con, index=False)
        make_booster(ML, 2, named=True).save_model(ml_path)
        args = ['checker', '--dataset', 'fixture', '--xgb-only', '--xgb-ml-model', str(ml_path), '--xgb-uo-model', str(uo_path)]
        cases = ((UO, 0, 'XGB OU feature order: match'),
                 ([*ML, 'OU'], 1, "XGB OU feature order mismatch at position 5: expected 'OU', got 'Days-Rest-Home'"))
        for columns, code, diagnostic in cases:
            with self.subTest(columns=columns):
                make_booster(columns, 3, named=True).save_model(uo_path)
                with patch.object(sys, 'argv', args), patch.object(checker, 'DATASET_DB', dataset), patch.object(
                    checker, 'find_latest_model', side_effect=AssertionError('NN discovery in XGB-only mode')
                ) as discover, patch.object(checker, 'load_model', side_effect=AssertionError('NN load in XGB-only mode')) as load, redirect_stdout(
                    io.StringIO()
                ) as stdout, redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(checker.main(), code)
                    discover.assert_not_called()
                    load.assert_not_called()
                    self.assertEqual(stdout.getvalue().splitlines(), [
                        'Training columns ML: 6', 'Training columns OU: 7',
                        f'XGB ML model input features: 6 ({ml_path})', 'XGB ML feature order: match',
                        f'XGB OU model input features: 7 ({uo_path})', diagnostic,
                    ])
                    self.assertEqual(stderr.getvalue(), '')

    def test_checker_reports_nn_load_failure_and_continues_all_checks(self):
        dataset = self.root / 'fixture.sqlite'
        ml_path = self.root / 'moneyline.json'
        uo_path = self.root / 'totals.json'
        nn_ml_path = self.root / 'Trained-Model-ML-synthetic.keras'
        nn_uo_path = self.root / 'Trained-Model-OU-synthetic.keras'
        with closing(sqlite3.connect(dataset)) as con:
            pd.DataFrame(columns=UO).to_sql('fixture', con, index=False)
        make_booster(ML, 2, named=True).save_model(ml_path)
        make_booster(UO, 3, named=True).save_model(uo_path)
        args = ['checker', '--dataset', 'fixture', '--xgb-ml-model', str(ml_path), '--xgb-uo-model', str(uo_path)]
        message = 'layer dense expected 2 variables but received 0'
        with patch.object(sys, 'argv', args), patch.object(checker, 'DATASET_DB', dataset), patch.object(
            checker, 'find_latest_model', side_effect=[nn_ml_path, nn_uo_path]
        ), patch.object(checker, 'load_model', side_effect=[ValueError(message), SimpleNamespace(input_shape=(None, 7))]) as load, redirect_stdout(
            io.StringIO()
        ) as stdout, redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(checker.main(), 1)
        self.assertEqual(load.call_args_list, [call(str(nn_ml_path), compile=False), call(str(nn_uo_path), compile=False)])
        self.assertEqual(stdout.getvalue().splitlines(), [
            'Training columns ML: 6', 'Training columns OU: 7',
            f'NN ML model load failed ({nn_ml_path}): {message}', f'NN OU model input features: 7 ({nn_uo_path})',
            f'XGB ML model input features: 6 ({ml_path})', 'XGB ML feature order: match',
            f'XGB OU model input features: 7 ({uo_path})', 'XGB OU feature order: match',
        ])
        self.assertEqual(stderr.getvalue(), '')

    def test_checker_xgb_only_rejects_explicit_nn_paths(self):
        for flag in ('--nn-ml-model', '--nn-uo-model'):
            with self.subTest(flag=flag), patch.object(sys, 'argv', ['checker', '--xgb-only', flag, 'unused.keras']), patch.object(
                checker, 'get_table_columns'
            ) as read_columns, patch.object(checker, 'load_model') as load, redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as failure:
                    checker.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertEqual(stdout.getvalue(), '')
                self.assertEqual(stderr.getvalue().splitlines()[-1], f'checker: error: --xgb-only cannot be combined with {flag}')
                read_columns.assert_not_called()
                load.assert_not_called()

    def test_checker_uses_exact_csv_headers_and_returns_failure(self):
        dataset = self.root / 'dataset.sqlite'
        frame_path = self.root / 'inference.csv'
        with closing(sqlite3.connect(dataset)) as con:
            pd.DataFrame(columns=['index', *UO, 'OU-Cover', 'TEAM_ID']).to_sql('dataset_2012-26', con, index=False)
        args = ['checker', '--frame-uo', str(frame_path)]
        cases = ((UO, 0, 'OU feature order: match'),
                 ([*UO[:-2], *UO[-2:][::-1]], 1, "OU feature order mismatch at position 6: expected 'Days-Rest-Home', got 'Days-Rest-Away'"),
                 ([*UO[:-1], 'GP'], 1, "OU duplicate inference features: 'GP'"),
                 (UO[:-1], 1, "OU feature order mismatch at position 7: expected 'Days-Rest-Away', got <end>"))
        for columns, expected_code, diagnostic in cases:
            with self.subTest(columns=columns):
                with frame_path.open('w', newline='', encoding='utf-8') as handle:
                    csv.writer(handle).writerow(columns)
                before = (dataset.read_bytes(), frame_path.read_bytes())
                with patch.object(sys, 'argv', args), patch.object(checker, 'DATASET_DB', dataset), patch.object(
                    checker, 'MODEL_DIR', self.root
                ), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(checker.main(), expected_code)
                self.assertEqual(stdout.getvalue().splitlines(), [
                    'Training columns ML: 6', 'Training columns OU: 7', diagnostic,
                    'NN ML model: not found', 'NN OU model: not found', 'XGB ML model: not found', 'XGB OU model: not found',
                ])
                self.assertEqual(stderr.getvalue(), '')
                self.assertEqual((dataset.read_bytes(), frame_path.read_bytes()), before)

    def test_checker_validates_stored_order_not_just_model_width(self):
        dataset = self.root / 'dataset.sqlite'
        with closing(sqlite3.connect(dataset)) as con:
            pd.DataFrame(columns=UO).to_sql('fixture', con, index=False)
        path = self.root / 'totals.json'
        args = ['checker', '--dataset', 'fixture', '--xgb-uo-model', str(path)]
        for columns, code, diagnostic in (
            (UO, 0, 'XGB OU feature order: match'),
            ([*ML, 'OU'], 1, "XGB OU feature order mismatch at position 5: expected 'OU', got 'Days-Rest-Home'"),
        ):
            with self.subTest(columns=columns):
                make_booster(columns, 3, named=True).save_model(path)
                before = path.read_bytes()
                with patch.object(sys, 'argv', args), patch.object(checker, 'DATASET_DB', dataset), patch.object(
                    checker, 'MODEL_DIR', self.root
                ), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(checker.main(), code)
                self.assertEqual(stdout.getvalue().splitlines(), [
                    'Training columns ML: 6', 'Training columns OU: 7',
                    'NN ML model: not found', 'NN OU model: not found', 'XGB ML model: not found',
                    f'XGB OU model input features: 7 ({path})', diagnostic,
                ])
                self.assertEqual(stderr.getvalue(), '')
                self.assertEqual(path.read_bytes(), before)
