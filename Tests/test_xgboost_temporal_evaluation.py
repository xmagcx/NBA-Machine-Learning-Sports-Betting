import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_trainer(kind):
    name = f"XGBoost_Model_{kind}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / "Train-Models" / f"{name}.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def games(trainer, day_count=40):
    rows = []
    for day, date in enumerate(pd.date_range("2025-01-01", periods=day_count)):
        for label in range(trainer.NUM_CLASSES):
            # Vary row counts, and give some same-day games a time component.
            for _ in range(1 + (day % 3 if label == 0 else 0)):
                date_text = date.date().isoformat()
                if label:
                    date_text += "T23:30:00-05:00"
                rows.append((date_text, day, label))
    frame = pd.DataFrame(rows, columns=["Date", "day", trainer.TARGET_COLUMN]).iloc[::-1]
    return frame.assign(OU=215.5)


class TestXGBoostTemporalEvaluation(unittest.TestCase):
    def test_cli_rejects_invalid_dates_and_insufficient_date_groups_before_training(self):
        for kind in ("ML", "UO"):
            trainer = load_trainer(kind)
            valid = games(trainer)
            cases = (
                (valid.drop(columns="Date"), "Missing required Date column."),
                (valid.assign(Date=None), "Date contains missing or invalid game dates."),
                (valid.assign(Date=20250101), "Date contains missing or invalid game dates."),
                (valid.assign(Date=valid.Date.mask(valid.index == 0, "2025-02-30")), "Date contains missing or invalid game dates."),
                (games(trainer, day_count=5), "Need at least 6 distinct game dates for 2 CV splits with calibration; found 5."),
            )
            for frame, message in cases:
                with self.subTest(kind=kind, message=message), patch.object(sys, "argv", ["trainer", "--splits", "2"]), patch.object(
                    trainer, "load_dataset", return_value=frame
                ), patch.object(trainer, "MODEL_DIR") as model_dir, patch.object(trainer.xgb, "train", side_effect=AssertionError("invalid dataset reached training")) as train, patch.object(
                    trainer.joblib, "dump"
                ) as dump, redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as failure:
                        trainer.main()
                    self.assertEqual(failure.exception.code, 2)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertEqual(stderr.getvalue().splitlines()[-1], f"trainer: error: {message}")
                    model_dir.mkdir.assert_not_called()
                    train.assert_not_called()
                    dump.assert_not_called()

    def test_cli_keeps_date_roles_disjoint_and_uses_the_selected_round(self):
        for kind in ("ML", "UO"):
            for method in ("sigmoid", "isotonic", "none"):
                with self.subTest(kind=kind, calibration=method):
                    self.run_training_with_spies(kind, method)

    def run_training_with_spies(self, kind, method):
        trainer = load_trainer(kind)
        frame = games(trainer)
        calls = []
        predictions = []
        saves = []

        def dmatrix(X, label=None, weight=None, feature_names=None):
            if feature_names is not None:
                self.assertEqual(feature_names, ["day"] if kind == "ML" else ["day", "OU"])
            # Preserve the trainers' existing difference: OU is a totals feature only.
            self.assertEqual(X.shape[1], 1 if kind == "ML" else 2)
            if kind == "UO":
                np.testing.assert_array_equal(X[:, 1], np.full(len(X), 215.5))
            return X[:, 0].astype(int), label

        def train(params, dtrain, *, num_boost_round, evals, verbose_eval, **kwargs):
            self.assertIs(evals[0][0], dtrain)
            self.assertEqual(evals[0][1], "train")
            self.assertEqual(evals[1][1], "val")
            self.assertEqual(num_boost_round, 4)
            calls.append((dtrain[0], evals[1][0][0]))
            sliced = Mock(spec=trainer.xgb.Booster)

            def predict(matrix):
                predictions.append(set(matrix[0]))
                return np.full((len(matrix[0]), trainer.NUM_CLASSES), 1 / trainer.NUM_CLASSES)

            sliced.predict.side_effect = predict
            sliced.save_model.side_effect = saves.append

            # A normal Booster retains all four rounds until trimmed by the callback.
            def slice_model(rounds):
                self.assertEqual(rounds, slice(None, 2))
                return sliced

            booster = MagicMock(spec=trainer.xgb.Booster)
            def set_attr(**attrs):
                booster.best_iteration = int(attrs["best_iteration"])
                booster.best_score = float(attrs["best_score"])

            booster.set_attr.side_effect = set_attr
            booster.num_boosted_rounds.return_value = 0
            booster.__getitem__.side_effect = slice_model
            self.assertIn("callbacks", kwargs, "training must retain only the selected boosting rounds")
            callback, = kwargs["callbacks"]
            callback.before_training(booster)
            # The final round wins on train and validation error, but not on validation log loss.
            for i, loss in enumerate([0.5, 0.25, 0.5, 0.75]):
                declining = 1 / (i + 1)
                self.assertFalse(callback.after_iteration(booster, i, {
                    "train": {"mlogloss": [declining], "merror": [declining]},
                    "val": {"mlogloss": [loss], "merror": [declining]},
                }))
            return callback.after_training(booster)

        params, _ = trainer.sample_params(np.random.default_rng(42), 42)
        args = ["trainer", "--dataset", "synthetic", "--trials", "1", "--splits", "2", "--calibration", method]
        with patch.object(sys, "argv", args), patch.object(trainer, "load_dataset", return_value=frame) as load, patch.object(
            trainer, "MODEL_DIR", MagicMock(spec=Path)
        ) as model_dir, patch.object(trainer, "sample_params", return_value=(params, 4)), patch.object(
            trainer.xgb, "DMatrix", side_effect=dmatrix
        ), patch.object(trainer.xgb, "train", side_effect=train), patch.object(trainer.joblib, "dump") as dump, redirect_stdout(
            io.StringIO()
        ) as stdout, redirect_stderr(io.StringIO()) as stderr:
            model_dir.__truediv__.side_effect = lambda name: Path("unused") / name
            trainer.main()
        load.assert_called_once_with("synthetic")
        self.assertEqual(stderr.getvalue(), "")
        self.assertIn("Test log loss:", stdout.getvalue())
        self.assertEqual(len(calls), 3)
        fit, validation = map(set, calls[-1])
        for train_dates, val_dates in calls:
            self.assertLess(max(train_dates), min(val_dates))
            for split in (train_dates, val_dates):
                for day in set(split):
                    self.assertEqual(np.count_nonzero(split == day), trainer.NUM_CLASSES + day % 3)
        for train_dates, val_dates in calls[:-1]:
            self.assertLessEqual(set(train_dates) | set(val_dates), fit)
        self.assertEqual(predictions[:2], [set(call[1]) for call in calls[:2]])
        self.assertEqual(predictions[-1], set(range(36, 40)))
        if method == "none":
            self.assertEqual(len(predictions), 3)
            self.assertEqual(fit | validation, set(range(36)))
            dump.assert_not_called()
        else:
            self.assertEqual(len(predictions), 4)
            self.assertLess(max(validation), min(predictions[-2]))
            self.assertLess(max(predictions[-2]), min(predictions[-1]))
            self.assertEqual(fit | validation | predictions[-2], set(range(36)))
            dump.assert_called_once()
            self.assertEqual(dump.call_args.args[0].method, method)
        self.assertEqual(len(saves), 1)
        self.assertIn(f"_{kind}_", saves[0])
        self.assertTrue(saves[0].endswith("_nb4.json"))
        if method != "none":
            saved = Path(saves[0])
            self.assertEqual(dump.call_args.args[1], saved.with_name(f"{saved.stem}_calibration.pkl"))
