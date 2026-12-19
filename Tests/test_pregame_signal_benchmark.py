import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_pregame_signals.py"
TABLE = 'fresh "prior-day"'
BASE = ("Date", "Date.1", "Home-Team-Win", "PLUS_MINUS", "PLUS_MINUS.1", "GP", "GP.1")
BOXSCORE = tuple(f"{stat}{suffix}" for suffix in ("", ".1")
                 for stat in ("PTS", "FGA", "OREB", "TOV", "FTA"))
EXCLUDED = ("Score", "OU", "ML_Home", "Days-Rest-Home", "Actual-Lineup")


def row(day, won, margin, home_points=105, away_points=100, gp=4):
    return (day, day, won, margin, 0, gp, 4,
            home_points, 90, 10, 12, 20, away_points, 90, 10, 12, 20,
            won, won, won, won, won)


class PregameSignalBenchmarkTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.db = self.work / "test # dataset.sqlite"
        self.rows = [
            row("2024-11-02", 0, -4, 99),
            row("2023-10-01", 1, 2),
            row("2024-11-01", 0, -6, 93),
            row("2023-12-30", 1, 3),
            row("2024-01-01", 0, -2, 97),
            row("2024-10-31", 1, 5),
            row("2024-05-01", 0, -8, None),
            row("2024-11-02", 1, 8, None),
            row("2024-11-01", 1, 9, gp=0),
            row("2023-09-30", 0, -1),
            row("2024-11-03", 1, 4),
        ]

    def create_db(self, rows, columns=BASE + BOXSCORE + EXCLUDED):
        quoted = '", "'.join(columns)
        table = TABLE.replace('"', '""')
        params = ",".join("?" for _ in columns)
        with closing(sqlite3.connect(self.db)) as con, con:
            con.execute(f'CREATE TABLE "{table}" ("{quoted}")')
            con.executemany(f'INSERT INTO "{table}" VALUES ({params})', rows)

    def run_cli(self, *extra, confirmed=True):
        command = [sys.executable, "-B", str(SCRIPT), "--dataset-db", str(self.db),
                   "--dataset-table", TABLE, "--train-start", "2023-10-01",
                   "--holdout-start", "2024-11-01", "--holdout-end", "2024-11-02"]
        if confirmed:
            command.append("--confirm-prior-day-rebuild")
        return subprocess.run(command + list(extra), capture_output=True, text=True)

    def test_common_rows_dates_training_rate_metrics_and_read_only(self):
        self.create_db(self.rows)
        before = self.db.read_bytes()
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertIn("Train [2023-10-01, 2024-11-01): joined=5 margin_eligible=5 common=4", result.stdout)
        self.assertIn("Holdout [2024-11-01, 2024-11-02]: joined=4 margin_eligible=3 common=2", result.stdout)
        self.assertIn("Training home-win rate: 0.750000", result.stdout)
        self.assertIn("home-win-rate log_loss=1.386294 brier=0.562500 accuracy=0.000000", result.stdout)
        for name in ("scoring-margin", "scoring-margin+estimated-offensive-efficiency"):
            self.assertRegex(result.stdout, rf"(?m)^{re.escape(name)} log_loss=\d+\.\d+ brier=\d+\.\d+ accuracy=\d+\.\d+$")
        self.assertIn("Rest/back-to-back excluded:", result.stdout)
        self.assertEqual(self.db.read_bytes(), before)
        self.assertEqual(list(self.work.iterdir()), [self.db])

    def test_missing_optional_source_reports_constraint_and_matches_baselines(self):
        self.create_db([r[:len(BASE)] for r in self.rows], BASE)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertIn("Estimated offensive efficiency excluded: missing source columns:", result.stdout)
        self.assertIn("joined=5 margin_eligible=5 common=5", result.stdout)
        self.assertIn("joined=4 margin_eligible=3 common=3", result.stdout)
        self.assertNotIn("scoring-margin+estimated-offensive-efficiency log_loss", result.stdout)

    def test_training_rate_and_fits_do_not_depend_on_holdout_labels_or_excluded_columns(self):
        self.create_db(self.rows)
        first = self.run_cli()
        with closing(sqlite3.connect(self.db)) as con, con:
            con.execute('UPDATE "fresh ""prior-day""" SET "Home-Team-Win" = 1 - "Home-Team-Win" '
                        'WHERE "Date" BETWEEN \'2024-11-01\' AND \'2024-11-02\'')
            con.execute('UPDATE "fresh ""prior-day""" SET "Score"=99, "OU"=99, "ML_Home"=99, '
                        '"Days-Rest-Home"=99, "Actual-Lineup"=99')
        second = self.run_cli()
        for result in (first, second):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
        fits = lambda result: [line for line in result.stdout.splitlines()
                               if line.startswith(("Fit ", "Training home-win rate:"))]
        self.assertEqual(len(fits(first)), 3)
        self.assertEqual(fits(first), fits(second))
        self.assertIn("home-win-rate log_loss=0.287682 brier=0.062500 accuracy=1.000000", second.stdout)

    def test_requires_explicit_rebuild_confirmation_and_does_not_create_missing_db(self):
        for confirmed, error in ((False, "--confirm-prior-day-rebuild"), (True, "unable to open database file")):
            with self.subTest(confirmed=confirmed):
                result = self.run_cli(confirmed=confirmed)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn(error, result.stderr)
                self.assertEqual(list(self.work.iterdir()), [])

    def test_invalid_dates_and_empty_holdout_fail_without_metrics(self):
        self.create_db(self.rows)
        before = self.db.read_bytes()
        for end, error in (("2024-10-30", "train-start < holdout-start <= holdout-end"),
                           ("20241102", "expected YYYY-MM-DD")):
            with self.subTest(end=end):
                result = self.run_cli("--holdout-end", end)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn(error, result.stderr)
                self.assertEqual(self.db.read_bytes(), before)
        result = self.run_cli("--holdout-start", "2024-12-01", "--holdout-end", "2024-12-31")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("No eligible scoring-margin rows in holdout.", result.stderr)
        self.assertEqual(self.db.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
