import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]


def load_trainer(family, kind):
    name = f"{family}_{kind}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / "Train-Models" / f"{name}.py")
    trainer = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"tensorflow": MagicMock()}):
        spec.loader.exec_module(trainer)
    return trainer


def games(kind):
    rows = []
    for day in range(21):
        date = f"2025-01-{day + 1:02}"
        for label in range(2 if kind == "ML" else 3):
            rows.append((date if label == 0 else date + "T23:30:00-05:00", day,
                         day * 10 + 5 if label else np.inf,
                         np.nan if day < 18 else 1000, label, label, 215.5))
    return pd.DataFrame(rows, columns=["Date", "day", "missing", "future_only",
                                       "Home-Team-Win", "OU-Cover", "OU"]).iloc[::-1]


class TestTemporalTrainingPreprocessing(unittest.TestCase):
    def test_nn_uses_fit_medians_and_validation_score_in_artifact_name(self):
        for kind in ("ML", "UO"):
            with self.subTest(kind=kind):
                trainer = load_trainer("NN_Model", kind)
                model, best = Mock(), Mock()
                model.fit.return_value = SimpleNamespace(history={"val_loss": [0.5, 0.3, 0.4],
                                                                 "val_accuracy": [0.95, 0.65, 0.90]})
                best.evaluate.return_value = (0.8, 0.15)
                trainer.tf.keras.models.load_model.return_value = best
                args = ["trainer", "--dataset", "synthetic", "--trials", "1", "--val-size", ".2", "--test-size", ".2"]
                for fake in (model, best):
                    fake.save.side_effect = lambda path: path.write_bytes(b"synthetic model")
                with TemporaryDirectory() as directory, patch.object(sys, "argv", args), patch.object(
                    trainer, "MODEL_DIR", Path(directory)
                ), patch.object(trainer, "load_dataset", return_value=games(kind)) as load, patch.object(
                    trainer, "build_model", return_value=model
                ), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                    trainer.main()
                    model_path, = Path(directory).glob("Trained-Model-*.keras")
                    sidecar = model_path.with_suffix(".keras.preprocess.json")
                    self.assertTrue(sidecar.is_file(), "trained NN artifact is missing its preprocessing sidecar")
                    saved_model, saved_sidecar = model_path.read_bytes(), sidecar.read_bytes()
                    contract = json.loads(saved_sidecar)
                    with redirect_stdout(io.StringIO()) as rerun_out, redirect_stderr(io.StringIO()) as rerun_err:
                        with self.assertRaises(SystemExit) as rejected:
                            trainer.main()
                    self.assertEqual(rejected.exception.code, 2)
                    self.assertEqual(rerun_out.getvalue(), "Trial 1/1: val loss 0.3000\n")
                    self.assertEqual(rerun_err.getvalue().splitlines()[-1],
                                     f"trainer: error: Refusing to overwrite an existing model or sidecar: {model_path}")
                    self.assertEqual((model_path.read_bytes(), sidecar.read_bytes()), (saved_model, saved_sidecar))
                    self.assertCountEqual(Path(directory).iterdir(), [model_path, sidecar])
                self.assertEqual([call.args for call in load.call_args_list], [("synthetic",), ("synthetic",)])
                fit, y_fit = model.fit.call_args.args
                val, y_val = model.fit.call_args.kwargs["validation_data"]
                test, y_test = best.evaluate.call_args.args
                classes = 2 if kind == "ML" else 3
                for X, y, days in ((fit, y_fit, range(12)), (val, y_val, range(12, 16)), (test, y_test, range(16, 21))):
                    expected = np.array([[day, day * 10 + 5 if label else 60, 0 if day < 18 else 1000]
                                         + ([215.5] if kind == "UO" else [])
                                         for day in days for label in reversed(range(classes))], dtype=float)
                    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                    np.testing.assert_allclose(X, expected)
                    np.testing.assert_array_equal(y, np.tile(np.arange(classes)[::-1], len(days)))
                prefix = "ML" if kind == "ML" else "OU"
                self.assertTrue(model_path.name.startswith(f"Trained-Model-{prefix}-65.0_"), model_path.name)
                self.assertEqual(contract["kind"], prefix)
                self.assertEqual(contract["columns"], ["day", "missing", "future_only"] + (["OU"] if kind == "UO" else []))
                self.assertEqual(contract["medians"], [5.5, 60, 0] + ([215.5] if kind == "UO" else []))
                self.assertEqual(contract["normalizer"], "row-l2-zero-unchanged")
                self.assertEqual(contract["imputer"], "finite-fit-median-zero-if-empty")
                self.assertEqual(contract["selection"], {"metric": "validation_loss", "value": 0.3})
                best.save.assert_called_once_with(model_path)
                calls = [call[0] for call in best.method_calls]
                self.assertLess(calls.index("save"), calls.index("evaluate"))
                self.assertEqual(err.getvalue(), "")
                self.assertEqual(out.getvalue(), f"Trial 1/1: val loss 0.3000\nBest val loss: 0.3000\n"
                                 f"Test accuracy: 0.1500\nTest loss: 0.8000\nSaved model: {model_path}\n")

    def test_logistic_fits_preprocessing_per_fold_and_holds_calibration_out(self):
        for kind in ("ML", "UO"):
            for method in ("sigmoid", "isotonic", "none"):
                with self.subTest(kind=kind, calibration=method):
                    self.run_logistic(kind, method)

    def run_logistic(self, kind, method):
        trainer = load_trainer("Logistic_Regression", kind)
        classes = 2 if kind == "ML" else 3
        fits, transforms, calibrated_on = [], [], []

        class ScalerSpy(StandardScaler):
            def fit(self, X, y=None, **kwargs):
                fits.append(np.asarray(X).copy())
                return super().fit(X, y, **kwargs)

            def transform(self, X, **kwargs):
                transforms.append(np.asarray(X).copy())
                return super().transform(X, **kwargs)

        def probabilities(X):
            return np.full((len(X), classes), 1 / classes)

        def classifier(**kwargs):
            return Mock(predict_proba=probabilities, predict=lambda X: np.zeros(len(X), dtype=int))

        def calibrator(model, *, method, cv):
            self.assertEqual(cv, "prefit")
            def fit(X, y):
                calibrated_on.append(set(X["day"]))
                model.predict_proba(X)
            return SimpleNamespace(fit=fit, predict=model.predict, predict_proba=model.predict_proba)

        args = ["trainer", "--dataset", "synthetic", "--trials", "1", "--splits", "2", "--calibration", method]
        with patch.object(sys, "argv", args), patch.object(trainer, "load_dataset", return_value=games(kind)) as load, patch.object(
            trainer, "StandardScaler", ScalerSpy
        ), patch.object(trainer, "LogisticRegression", side_effect=classifier), patch.object(
            trainer, "CalibratedClassifierCV", side_effect=calibrator
        ), patch.object(trainer, "classification_report", return_value="mock report"), redirect_stdout(
            io.StringIO()
        ) as out, redirect_stderr(io.StringIO()) as err:
            trainer.main()
        load.assert_called_once_with("synthetic")
        self.assertEqual(err.getvalue(), "")
        loss = np.log(classes)
        self.assertEqual(out.getvalue(), f"Trial 1/1: val log loss {loss:.4f}\nBest val log loss: {loss:.4f}\n"
                         f"Test accuracy: {1 / classes:.4f}\nTest log loss: {loss:.4f}\nClassification report:\nmock report\n")
        end = 18 if method == "none" else 16
        starts = (end - 2 * (end // 3), end - end // 3, end)
        self.assertEqual(len(fits), 3)
        for X, stop in zip(fits, starts):
            self.assert_batch(X, classes, range(stop), stop)
        expected = [(0, starts[0], starts[0]), (starts[0], starts[1], starts[0]),
                    (0, starts[1], starts[1]), (starts[1], end, starts[1]), (0, end, end)]
        if method != "none":
            expected.append((end, 18, end))
        self.assertEqual(calibrated_on, [] if method == "none" else [{16, 17}])
        expected.extend([(18, 21, end)] * 2)
        self.assertEqual(len(transforms), len(expected))
        for X, (start, stop, fit_stop) in zip(transforms, expected):
            self.assert_batch(X, classes, range(start, stop), fit_stop)

    def assert_batch(self, X, classes, days, fit_stop):
        np.testing.assert_array_equal(X[:, 0], np.repeat(list(days), classes))
        np.testing.assert_array_equal(X[classes - 1::classes, 1], fit_stop * 5)
        np.testing.assert_array_equal(X[X[:, 0] < 18, 2], 0)
        self.assertEqual(X.shape[1], 3 + (classes == 3))
        if classes == 3:
            np.testing.assert_array_equal(X[:, -1], 215.5)

    def test_rejects_missing_invalid_and_insufficient_game_dates(self):
        for family in ("NN_Model", "Logistic_Regression"):
            for kind in ("ML", "UO"):
                trainer = load_trainer(family, kind)
                frame = games(kind)
                for data, message in (
                    (frame.drop(columns="Date"), "Missing required Date column."),
                    (frame.assign(Date=None), "Date contains missing or invalid game dates."),
                    (frame.iloc[:1], "Not enough distinct game dates for chronological partitions."),
                ):
                    with self.subTest(family=family, kind=kind, message=message), patch.object(
                        sys, "argv", ["trainer"]
                    ), patch.object(trainer, "load_dataset", return_value=data), patch.object(
                        trainer, "MODEL_DIR" if family == "NN_Model" else "LogisticRegression"
                    ) as mutation, redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                        with self.assertRaises(SystemExit) as failure:
                            trainer.main()
                        self.assertEqual(failure.exception.code, 2)
                        self.assertEqual(out.getvalue(), "")
                        self.assertEqual(err.getvalue().splitlines()[-1], f"trainer: error: {message}")
                        self.assertEqual(mutation.mock_calls, [])

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow not installed; NN flow uses mocks")
    def test_synthetic_keras_artifact_round_trip(self):
        import tensorflow
        from src.Utils.NN_Feature_Contract import fit_preprocessor, load_preprocessor, save_model_with_preprocessor, transform_live

        values = np.array([[0., 0., 0.], [3., -4., 12.], [0., 2., 0.]])
        frame = pd.DataFrame(values, columns=["home", "away", "rest"])
        model = tensorflow.keras.Sequential([
            tensorflow.keras.Input(shape=(3,)), tensorflow.keras.layers.Dense(2, activation="softmax"),
        ])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "Trained-Model-ML-65.0_contract-v1.keras"
            save_model_with_preprocessor(model, path, "ML", fit_preprocessor(frame), .3)
            restored = tensorflow.keras.models.load_model(path, compile=False)
            self.assertEqual(restored.input_shape, (None, 3))
            self.assertEqual(restored.output_shape, (None, 2))
            np.testing.assert_array_equal(
                transform_live(load_preprocessor(path, "ML"), frame[["rest", "home", "away"]]),
                tensorflow.keras.utils.normalize(values, axis=1),
            )
