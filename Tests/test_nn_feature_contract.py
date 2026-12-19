import hashlib
import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd


def l2(values, axis):
    norm = np.linalg.norm(values, axis=axis, keepdims=True)
    return values / np.where(norm == 0, 1, norm)


class TestNNFeatureContract(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("nn_contract_test_runner", root / "src/Predict/NN_Runner.py")
        self.runner = importlib.util.module_from_spec(spec)
        self.load = Mock(side_effect=lambda path, **kwargs: self.models[Path(path)])
        tf = SimpleNamespace(keras=SimpleNamespace(utils=SimpleNamespace(normalize=l2)))
        with patch.dict(sys.modules, {"tensorflow": tf, "keras.models": SimpleNamespace(load_model=self.load)}):
            spec.loader.exec_module(self.runner)
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.runner.MODEL_DIR = self.directory
        self.runner.LEGACY_MODEL_DIR = self.directory / "legacy"
        self.runner.LEGACY_MODEL_DIR.mkdir()
        self.models = {}
        self.ml_columns = ["STAT", "STAT.1", "Days-Rest-Home", "Days-Rest-Away"]
        self.frame = pd.DataFrame([[3., 4., 0., 0.]], columns=["STAT", "STAT", *self.ml_columns[-2:]])
        self.out = self.enterContext(redirect_stdout(io.StringIO()))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))

    def artifact(self, kind, score, columns=None, medians=None, output_width=None):
        name = f"Trained-Model-{kind}-{score}"
        base = self.runner.LEGACY_MODEL_DIR
        if columns is not None:
            base = self.directory
            name += "_contract-v1"
        path = base / f"{name}.keras"
        path.write_bytes(name.encode())
        classes = 2 if kind == "ML" else 3
        model = Mock(input_shape=(None, len(columns) if columns else 4 + (kind == "OU")),
                     output_shape=(None, output_width or classes),
                     predict=Mock(return_value=np.array([[.25, .75]] if classes == 2 else [[.6, .3, .1]])))
        self.models[path] = model
        if columns is not None:
            contract = {"version": 1, "kind": kind, "columns": columns, "medians": medians,
                        "imputer": "finite-fit-median-zero-if-empty", "normalizer": "row-l2-zero-unchanged",
                        "selection": {"metric": "validation_loss", "value": .3},
                        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            path.with_suffix(".keras.preprocess.json").write_text(json.dumps(contract), encoding="utf-8")
        return path, model

    def run_nn(self, data=None, total=220):
        self.runner.nn_runner(data, [total], self.frame, [("HOME", "AWAY")], [100], [100], False)

    def assert_output(self, total=220):
        self.assertEqual(self.out.getvalue(),
                         f"\x1b[32mHOME\x1b[0m\x1b[36m (75.0%)\x1b[0m vs \x1b[31mAWAY\x1b[0m: "
                         f"\x1b[35mUNDER \x1b[0m{total}\x1b[0m\x1b[36m (60.0%)\x1b[0m\n"
                         "---------------------Expected Value--------------------\n"
                         "HOME EV: \x1b[32m50.0\x1b[0m\nAWAY EV: \x1b[31m-50.0\x1b[0m\n")

    def test_contract_orders_named_inputs_imputes_and_beats_legacy_scores(self):
        _, old_ml = self.artifact("ML", 99)
        _, old_ou = self.artifact("OU", 99)
        _, ml = self.artifact("ML", 50, [self.ml_columns[i] for i in (1, 0, 2, 3)], [6, 7, 8, 9])
        _, ou = self.artifact("OU", 49, ["OU", *self.ml_columns], [12, 10, 11, 0, 0])
        self.frame.iloc[0, 0] = np.nan
        self.frame.iloc[0, 1] = -np.inf
        before = self.frame.copy()
        self.run_nn(data=np.full((1, 4), np.nan), total=220)
        ml.predict.assert_called_once()
        np.testing.assert_allclose(ml.predict.call_args.args[0], l2(np.array([[6, 7, 0, 0]]), 1))
        np.testing.assert_allclose(ou.predict.call_args.args[0], l2(np.array([[220, 10, 11, 0, 0]]), 1))
        pd.testing.assert_frame_equal(self.frame, before)
        old_ml.predict.assert_not_called()
        old_ou.predict.assert_not_called()
        self.assertEqual(self.err.getvalue(), "")
        self.assert_output()

    def test_legacy_preserves_finite_input_and_discloses_unverified_preprocessing(self):
        ml_path, ml = self.artifact("ML", 70)
        ou_path, ou = self.artifact("OU", 60)
        data = l2(self.frame.to_numpy(), 1)
        self.run_nn(data)
        np.testing.assert_array_equal(ml.predict.call_args.args[0], data)
        np.testing.assert_allclose(ou.predict.call_args.args[0], l2(np.array([[3, 4, 0, 0, 220]]), 1))
        self.assertEqual(self.err.getvalue(), "".join(
            f"Warning: NN {kind} legacy model {path.name}: feature order and training preprocessing are unverified.\n"
            for kind, path in (("ML", ml_path), ("OU", ou_path))))
        self.assert_output()

    def test_incompatible_totals_cannot_emit_moneyline_predictions(self):
        _, ml = self.artifact("ML", 70, self.ml_columns, [0] * 4)
        path, ou = self.artifact("OU", 60, [*self.ml_columns, "WRONG", "OU"], [0] * 6)
        with self.assertRaisesRegex(ValueError, "No compatible NN OU model") as failure:
            self.run_nn(l2(self.frame.to_numpy(), 1))
        self.assertIn(path.name, str(failure.exception))
        self.assertIn("feature mismatch", str(failure.exception))
        ml.predict.assert_not_called()
        ou.predict.assert_not_called()
        self.assertEqual(self.out.getvalue(), "")
        self.assertEqual(self.err.getvalue(), "")

    def test_marked_artifact_with_wrong_model_bytes_cannot_be_used_as_legacy(self):
        path, model = self.artifact("ML", 70, self.ml_columns, [0] * 4)
        path.write_bytes(b"wrong model bytes")
        self.artifact("OU", 60)
        with self.assertRaisesRegex(ValueError, "sidecar does not match model bytes"):
            self.run_nn(l2(self.frame.to_numpy(), 1))
        self.load.assert_not_called()
        model.predict.assert_not_called()
        self.assertEqual(self.out.getvalue(), "")
        self.assertEqual(self.err.getvalue(), "")

    def test_unloadable_legacy_candidate_is_skipped_with_actionable_error(self):
        bad_path, bad_ml = self.artifact("ML", 99)
        good_path, ml = self.artifact("ML", 70)
        ou_path, ou = self.artifact("OU", 60)
        message = "Layer 'dense' expected 2 variables, but received 0 variables"

        def load(path, *, compile):
            self.assertFalse(compile)
            path = Path(path)
            if path == bad_path:
                raise ValueError(message)
            return self.models[path]

        self.load.side_effect = load
        self.run_nn(l2(self.frame.to_numpy(), 1))
        bad_ml.predict.assert_not_called()
        ml.predict.assert_called_once()
        ou.predict.assert_called_once()
        self.assert_output()
        self.assertEqual(self.err.getvalue(),
                         f"NN ML skipped {bad_path.name}: Keras could not load artifact in this environment: {message}.\n"
                         f"Warning: NN ML legacy model {good_path.name}: feature order and training preprocessing are unverified.\n"
                         f"Warning: NN OU legacy model {ou_path.name}: feature order and training preprocessing are unverified.\n")

    def test_legacy_rejects_missing_values_without_guessing_medians(self):
        _, ml = self.artifact("ML", 70)
        self.artifact("OU", 60)
        self.frame.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "legacy preprocessing requires finite inputs"):
            self.run_nn(l2(self.frame.to_numpy(), 1))
        ml.predict.assert_not_called()
        self.assertEqual(self.out.getvalue(), "")
        self.assertEqual(self.err.getvalue(), "")
