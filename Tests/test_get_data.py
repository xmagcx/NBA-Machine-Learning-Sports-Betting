import importlib.util
import sqlite3
from contextlib import closing
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

GET_DATA_PATH = Path(__file__).resolve().parents[1] / "src" / "Process-Data" / "Get_Data.py"
SPEC = importlib.util.spec_from_file_location("get_data", GET_DATA_PATH)
get_data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(get_data)


class TestGetData(unittest.TestCase):

    def test_iter_dates_inclusive(self):
        dates = list(get_data.iter_dates(date(2025, 1, 1), date(2025, 1, 3)))
        self.assertEqual(dates, [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)])

    def test_select_current_season(self):
        config = {
            "get-data": {
                "2025-26": {
                    "start_date": "2025-10-01",
                    "end_date": "2026-06-01",
                    "start_year": "2025",
                    "end_year": "2026"
                }
            }
        }
        season_key, value, start_date, end_date = get_data.select_current_season(
            config, date(2025, 12, 1)
        )
        self.assertEqual(season_key, "2025-26")
        self.assertEqual(value["start_year"], "2025")
        self.assertEqual(start_date, date(2025, 10, 1))
        self.assertEqual(end_date, date(2026, 6, 1))

    def test_get_table_dates_ignores_non_dates(self):
        with closing(sqlite3.connect(":memory:")) as con, con:
            con.execute('CREATE TABLE "2025-01-01" (id INTEGER)')
            con.execute('CREATE TABLE "not_a_date" (id INTEGER)')
            table_dates = get_data.get_table_dates(con)
        self.assertEqual(table_dates, [date(2025, 1, 1)])

    def test_fetch_data_retries_until_non_empty(self):
        df_empty = pd.DataFrame(data={})
        df_ok = pd.DataFrame({"A": [1]})
        with mock.patch.object(get_data, "get_json_data", return_value={"resultSets": []}) as mock_json, \
             mock.patch.object(get_data, "to_data_frame", side_effect=[df_empty, df_ok]), \
             mock.patch.object(get_data.time, "sleep"):
            result = get_data.fetch_data("http://example.com", date(2025, 1, 1), "2025", "2025-26")
        self.assertFalse(result.empty)
        self.assertEqual(mock_json.call_count, 2)

    @staticmethod
    def run_refresh(config, db_path, today, **options):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = get_data.main(config=config, db_path=db_path, today=today, **options)
        return result, stdout.getvalue(), stderr.getvalue()

    @staticmethod
    def snapshots(db_path):
        # Use the same snapshot discovery interface as the refresh consumer.
        with closing(sqlite3.connect(db_path)) as con:
            return {
                day.isoformat(): pd.read_sql_query(f'SELECT * FROM "{day.isoformat()}"', con)
                .to_dict(orient="records")
                for day in get_data.get_table_dates(con)
            }

    def test_default_retries_internal_gap_without_replacing_snapshots(self):
        config = {
            "data_url": "http://example.com/{}/{}/{}/{}/{}",
            "get-data": {
                "2024-25": {"start_date": "2024-10-01", "end_date": "2024-10-02", "start_year": "2024"},
                "2025-26": {"start_date": "2025-10-01", "end_date": "2025-10-06", "start_year": "2025"},
            },
        }
        today = date(2025, 10, 4)
        original = {
            "2025-10-01": [{"A": 101}],
            "2025-10-03": [{"A": 103}],
            "2025-10-04": [{"A": 104}],
        }
        gap_url = "http://example.com/10/2/2025/2025/2025-26"
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.sqlite"
            with closing(sqlite3.connect(db_path)) as con:
                for day, rows in original.items():
                    pd.DataFrame(rows).to_sql(day, con, index=False)

            empty = [{"headers": ["A"], "rowSet": []}]
            ready = [{"headers": ["A"], "rowSet": [[102]]}]
            with mock.patch.object(get_data, "get_json_data", side_effect=[empty] * 3 + [ready]) as request, \
                 mock.patch.object(get_data.time, "sleep"):
                self.assertEqual(self.run_refresh(config, db_path, today), (
                    None, "Getting data: 2025-10-02\nNo data returned for: 2025-10-02\n", "",
                ))
                self.assertEqual(request.call_args_list, [mock.call(gap_url)] * 3)
                self.assertEqual(self.snapshots(db_path), original)

                self.assertEqual(self.run_refresh(config, db_path, today), (
                    None, "Getting data: 2025-10-02\n", "",
                ))
                self.assertEqual(request.call_args_list, [mock.call(gap_url)] * 4)
                expected = {**original, "2025-10-02": [{"A": 102, "Date": "2025-10-02"}]}
                self.assertEqual(self.snapshots(db_path), expected)

                self.assertEqual(self.run_refresh(config, db_path, today), (
                    None, "No new dates to fetch. Latest date: 2025-10-04\n", "",
                ))
                self.assertEqual(request.call_args_list, [mock.call(gap_url)] * 4)
                self.assertEqual(self.snapshots(db_path), expected)

    def test_explicit_backfill_limits_season_and_excludes_today(self):
        config = {
            "data_url": "http://example.com/{}/{}/{}/{}/{}",
            "get-data": {
                "2024-25": {"start_date": "2024-10-01", "end_date": "2024-10-02", "start_year": "2024"},
                "2025-26": {"start_date": "2025-10-01", "end_date": "2025-10-03", "start_year": "2025"},
            },
        }
        ready = [{"headers": ["A"], "rowSet": [[1]]}]
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.sqlite"
            with mock.patch.object(get_data, "get_json_data", return_value=ready) as request, \
                 mock.patch.object(get_data.time, "sleep"):
                self.assertEqual(self.run_refresh(config, db_path, date(2025, 10, 2),
                                                  backfill=True, season="2025-26"), (
                    None, "Backfilling 1 dates for season 2025-26.\nGetting data: 2025-10-01\n", "",
                ))
            request.assert_called_once_with("http://example.com/10/1/2025/2025/2025-26")
            self.assertEqual(self.snapshots(db_path), {"2025-10-01": [{"A": 1, "Date": "2025-10-01"}]})

    def test_main_fetches_only_new_dates(self):
        config = {
            "data_url": "http://example.com",
            "get-data": {
                "2025-26": {
                    "start_date": "2025-10-01",
                    "end_date": "2025-10-03",
                    "start_year": "2025",
                    "end_year": "2026"
                }
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.sqlite"
            with closing(sqlite3.connect(db_path)) as con, con:
                con.execute('CREATE TABLE "2025-10-01" (id INTEGER)')

            called_dates = []

            def fake_fetch_data(url, date_pointer, start_year, season_key):
                called_dates.append(date_pointer)
                return pd.DataFrame({"A": [1]})

            with mock.patch.object(get_data, "fetch_data", side_effect=fake_fetch_data), \
                 mock.patch.object(get_data.time, "sleep"):
                get_data.main(config=config, db_path=db_path, today=date(2025, 10, 3))

            self.assertEqual(called_dates, [date(2025, 10, 2), date(2025, 10, 3)])
