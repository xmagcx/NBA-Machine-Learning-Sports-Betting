import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

import main


HOME = "LA Clippers"
AWAY = "Boston Celtics"
OTHER = "Atlanta Hawks"
COLUMNS = ["Home Team", "Away Team", "Date", "Status", "Completed UTC"]
TARGET = ("Los Angeles Clippers", AWAY, "2026-11-03T02:30Z", "Scheduled", None)
AS_OF = datetime(2026, 11, 3, 0, tzinfo=timezone.utc)
STATS = pd.DataFrame([
    (1610612746, "Los Angeles Clippers", 3),
    (1610612738, AWAY, 2),
], columns=["TEAM_ID", "TEAM_NAME", "PTS"])
ODDS = {f"{HOME}:{AWAY}": {
    "under_over_odds": 215, HOME: {"money_line_odds": -110}, AWAY: {"money_line_odds": 100},
}}


def rest_features(rows, columns=COLUMNS, as_of=AS_OF):
    schedule = pd.DataFrame(rows, columns=columns)
    schedule["Date"] = pd.to_datetime(schedule["Date"], utc=True)
    untouched = schedule.copy(deep=True)
    data, totals, frame, home_odds, away_odds = main.create_todays_games_data(
        [(HOME, AWAY)], STATS, ODDS, schedule, as_of,
    )
    pd.testing.assert_frame_equal(schedule, untouched)
    assert frame.columns.tolist() == ["PTS", "PTS", "Days-Rest-Home", "Days-Rest-Away"]
    assert (totals, home_odds, away_odds) == ([215], [-110], [100])
    return data[0, -2:]


class TestPredictionRest(unittest.TestCase):
    def test_utc_tipoff_and_nba_dates_across_dst_and_midnight(self):
        rows = [
            (AWAY, OTHER, "2026-10-31T01:00Z", "Final", "2026-10-31T03:00Z"),
            (OTHER, HOME, "2026-11-01T03:30Z", "Final", "2026-11-01T06:00Z"),
            (AWAY, OTHER, "2026-11-02T03:00Z", "Final", "2026-11-02T05:00Z"),
            TARGET,
            (OTHER, HOME, "2026-11-03T02:30Z", "Scheduled", None),
            (AWAY, OTHER, "2026-11-05T00:00Z", "Scheduled", None),
        ]
        # The old home game tipped Oct 31 ET before the DST switch; the away game
        # tipped Nov 1 ET. The target tips Nov 2 ET, regardless of the as-of time.
        for as_of in (AS_OF, datetime(2026, 11, 3, 3, tzinfo=timezone.utc)):
            with self.subTest(as_of=as_of):
                self.assertEqual(rest_features(rows, as_of=as_of).tolist(), [2, 1])

    def test_same_nba_date_is_zero_even_when_tipoffs_are_on_different_utc_dates(self):
        rows = [(OTHER, HOME, "2026-11-02T20:00Z", "Final", "2026-11-02T23:00Z"), TARGET]
        home, away = rest_features(rows)
        self.assertEqual(home, 0)
        self.assertTrue(pd.isna(away))

    def test_postponements_do_not_mask_last_completed_game(self):
        rows = [
            (HOME, OTHER, "2026-11-01T01:00Z", "Final", "2026-11-01T04:00Z"),
            (OTHER, HOME, "2026-11-02T01:00Z", "Postponed", "2026-11-02T03:00Z"),
            (OTHER, AWAY, "2026-11-02T01:00Z", "Cancelled", None),
            TARGET,
        ]
        home, away = rest_features(rows)
        self.assertEqual(home, 2)
        self.assertTrue(pd.isna(away))

    def test_newer_unverified_game_makes_rest_unknown_without_masking_other_team(self):
        for status, completed in [
            (None, None), ("Scheduled", None), ("Final", None),
            ("Final", "2026-11-03T00:15Z"),  # The final is not known as of the batch.
            ("Final", "2026-11-03T02:30Z"),  # The final is exactly at target tipoff.
            ("Final", "2026-11-02T00:00Z"),  # Impossible: before its own tipoff.
            ("Final", "2026-11-02 03:00"),  # Completion timestamp has no timezone.
        ]:
            with self.subTest(status=status, completed=completed):
                rows = [
                    (HOME, OTHER, "2026-11-01T01:00Z", "Final", "2026-11-01T04:00Z"),
                    (AWAY, OTHER, "2026-11-01T01:00Z", "Final", "2026-11-01T04:00Z"),
                    (OTHER, HOME, "2026-11-02T01:00Z", status, completed), TARGET,
                ]
                as_of = datetime(2026, 11, 3, 3, tzinfo=timezone.utc) if completed == "2026-11-03T02:30Z" else AS_OF
                home, away = rest_features(rows, as_of=as_of)
                self.assertTrue(pd.isna(home))
                self.assertEqual(away, 2)

    def test_missing_ambiguous_or_postponed_target_does_not_guess(self):
        for targets in [[], [TARGET, TARGET], [(*TARGET[:3], "Postponed", None)]]:
            with self.subTest(targets=targets):
                self.assertTrue(pd.isna(rest_features(targets)).all())

    def test_score_only_csv_does_not_verify_completion_and_loads_utc(self):
        schedule = main.load_schedule()
        self.assertEqual(schedule.iloc[0]["Date"], pd.Timestamp("2026-10-20T19:00Z"))
        self.assertNotIn("Status", schedule)
        rows = [
            (HOME, OTHER, "2026-11-01T01:00Z", "100 - 90"), (*TARGET[:3], None),
        ]
        self.assertTrue(pd.isna(rest_features(rows, COLUMNS[:3] + ["Result"])).all())
