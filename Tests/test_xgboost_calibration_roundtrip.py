import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV

from src.Utils import XGBoost_Feature_Contract as contract


ROOT = Path(__file__).resolve().parents[1]
BASE_COLUMNS = ["signal", *contract.REST_COLUMNS]


class TestCalibrationRoundTrip(unittest.TestCase):
    def run_python(self, source, *args):
        return subprocess.run(
            [sys.executable, "-B", "-c", source, *map(str, args)], cwd=ROOT,
            capture_output=True, text=True, timeout=60,
        )

    def test_default_calibration_matches_trainer_probabilities_in_fresh_process(self):
        for kind, count, target in (("ML", 2, "Home-Team-Win"), ("UO", 3, "OU-Cover")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                columns = BASE_COLUMNS.copy()
                if kind == "UO":
                    columns.insert(1, "OU")
                rows = [
                    [str(date.date()), label, *([215.5] if kind == "UO" else []), 1, 2,
                     (label + (day % 5 == 0)) % count]
                    for day, date in enumerate(pd.date_range("2025-01-01", periods=24))
                    for label in range(count)
                ]
                frame = pd.DataFrame(rows, columns=["Date", *columns, target])
                predict_proba = CalibratedClassifierCV.predict_proba
                train = xgb.train
                held_out = []

                def record(calibrator, values):
                    probs = predict_proba(calibrator, values)
                    held_out.append((values.tolist(), probs))
                    return probs

                def tiny_train(params, matrix, **kwargs):
                    kwargs["num_boost_round"] = 4
                    return train({**params, "nthread": 1, "min_child_weight": 0, "gamma": 0}, matrix, **kwargs)

                module = f"src.Train-Models.XGBoost_Model_{kind}"
                script = ROOT / Path(*module.split(".")).with_suffix(".py")
                with patch.object(sys, "argv", [str(script), "--trials", "1", "--splits", "2", "--model-dir", directory]), patch.object(
                    contract, "open_dataset_readonly", return_value=nullcontext(None)
                ), patch.object(pd, "read_sql_query", return_value=frame), patch.object(xgb, "train", side_effect=tiny_train), patch.object(
                    CalibratedClassifierCV, "predict_proba", record
                ), redirect_stdout(io.StringIO()) as stdout:
                    if kind == "ML":
                        runpy.run_path(str(script), run_name="__main__")
                    else:
                        runpy.run_module(module, run_name="__main__", alter_sys=True)
                model_path, = Path(directory).glob("*.json")
                sidecar, = Path(directory).glob("*.pkl")
                self.assertIn(f"Saved calibration: {sidecar}\n", stdout.getvalue())
                (values, expected), = held_out
                result = self.run_python('''
import json, sys
from pathlib import Path
import pandas as pd
import xgboost as xgb
from src.Predict import XGBoost_Runner as runner
path = Path(sys.argv[1])
model = xgb.Booster()
model.load_model(path)
assert model.feature_names == json.loads(sys.argv[2]), model.feature_names
frame = pd.DataFrame(json.loads(sys.argv[3]), columns=model.feature_names)
calibrator = runner.load_calibrator(path, model, int(sys.argv[4]))
assert calibrator is not None
probs = runner._predict_probs(model, frame, calibrator)
raw = runner._predict_probs(model, frame)
assert abs(probs - raw).max() > 1e-6, 'fixture does not distinguish calibration from raw inference'
print(json.dumps(probs.tolist()))
''', model_path, json.dumps(columns), json.dumps(values), count)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                np.testing.assert_allclose(json.loads(result.stdout), expected, rtol=0, atol=1e-12)

    def test_live_runner_allows_absence_but_refuses_corrupt_or_incompatible_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            boosters = {}
            for kind, count in (("ML", 2), ("UO", 3)):
                columns = BASE_COLUMNS if kind == "ML" else ["signal", "OU", *contract.REST_COLUMNS]
                values = np.arange(count * len(columns), dtype=float).reshape(count, -1)
                labels = np.arange(count)
                matrix = xgb.DMatrix(values, label=labels, feature_names=columns, nthread=1)
                booster = xgb.train({"objective": "multi:softprob", "num_class": count, "nthread": 1}, matrix, 1)
                contract.store_feature_contract(booster, kind, columns)
                paths[kind] = Path(directory) / f"XGBoost_50%_{kind}.json"
                booster.save_model(paths[kind])
                boosters[kind] = values, labels, columns
            sidecar = paths["UO"].with_name(f"{paths['UO'].stem}_calibration.pkl")
            live = '''
import sys
from pathlib import Path
import pandas as pd
from src.Predict import XGBoost_Runner as runner
runner.MODEL_DIR = Path(sys.argv[1])
frame = pd.DataFrame([[1, 1, 2]], columns=['signal', 'Days-Rest-Home', 'Days-Rest-Away'])
try:
    runner.xgb_runner(None, [215.5], frame, [('Home', 'Away')], [110], [110], False)
except ValueError as error:
    assert runner.xgb_ml is None and runner.xgb_uo is None, 'partial model cache'
    sys.exit(str(error))
'''
            original = {kind: path.read_bytes() for kind, path in paths.items()}
            absent = self.run_python(live, directory)
            self.assertEqual(absent.returncode, 0, absent.stderr)
            self.assertEqual(absent.stderr, "")
            self.assertIn("Expected Value", absent.stdout)

            def check_rejection():
                before = sidecar.read_bytes()
                invalid = self.run_python(live, directory)
                self.assertEqual(invalid.returncode, 1, invalid.stderr)
                self.assertEqual(invalid.stdout, "")
                self.assertEqual(invalid.stderr, f"Cannot use XGBoost calibration {sidecar}. Retrain in a fresh output directory.\n")
                self.assertEqual(sidecar.read_bytes(), before)
                self.assertEqual({kind: path.read_bytes() for kind, path in paths.items()}, original)

            sidecar.write_bytes(b"not a joblib file")
            with self.subTest(sidecar="corrupt"):
                check_rejection()
            joblib.dump(None, sidecar)
            with self.subTest(sidecar="wrong type"):
                check_rejection()
            with self.subTest(sidecar="different booster"):
                from src.Utils.XGBoost_Calibration import BoosterWrapper
                values, labels, columns = boosters["UO"]
                other = xgb.train({"objective": "multi:softprob", "num_class": 3, "nthread": 1},
                                  xgb.DMatrix(values, label=labels, feature_names=columns, nthread=1), 2)
                contract.store_feature_contract(other, "UO", columns)
                calibrator = CalibratedClassifierCV(BoosterWrapper(other, 3), cv="prefit")
                calibrator.fit(values, labels)
                joblib.dump(calibrator, sidecar)
                check_rejection()
