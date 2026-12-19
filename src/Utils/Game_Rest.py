"""Compute live rest from scheduled tipoffs and explicitly verified finals."""

import pandas as pd

from src.Utils.Team_Identity import team_id


NBA_TIMEZONE = "America/New_York"
DID_NOT_PLAY = {"postponed", "canceled", "cancelled"}
TARGET_STATUSES = {"scheduled", "in progress", "final"}
REQUIRED_COLUMNS = {"Home Team", "Away Team", "Date", "Status", "Completed UTC"}
MISSING_REST = float("nan")


def _completion_utc(value):
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT
    return timestamp.tz_convert("UTC") if timestamp.tzinfo is not None else pd.NaT


class ScheduleRest:
    def __init__(self, schedule, as_of):
        self._games = None
        if not REQUIRED_COLUMNS.issubset(schedule.columns):
            return
        as_of = pd.Timestamp(as_of)
        if as_of.tzinfo is None:
            as_of = as_of.tz_localize(NBA_TIMEZONE, ambiguous="NaT", nonexistent="NaT")
        if pd.isna(as_of):
            return
        self._as_of = as_of.tz_convert("UTC")
        tipoff = pd.to_datetime(schedule["Date"], utc=True, format="mixed", errors="coerce")
        self._games = pd.DataFrame({
            "home": schedule["Home Team"].map(team_id),
            "away": schedule["Away Team"].map(team_id),
            "tipoff": tipoff,
            "game_day": tipoff.dt.tz_convert(NBA_TIMEZONE).dt.date,
            "status": schedule["Status"].astype("string").fillna("").str.strip().str.casefold(),
            "completion": pd.to_datetime(schedule["Completed UTC"].map(_completion_utc), utc=True),
        })

    def for_matchup(self, home, away):
        games = self._games
        if games is None:
            return MISSING_REST, MISSING_REST
        home_id, away_id = team_id(home), team_id(away)
        day = self._as_of.tz_convert(NBA_TIMEZONE).date()
        matchup = games.loc[(games["home"] == home_id) & (games["away"] == away_id)]
        target = matchup.loc[matchup["game_day"] == day]
        if len(target) != 1 or not target["status"].isin(TARGET_STATUSES).all():
            return MISSING_REST, MISSING_REST
        cutoff = target["tipoff"].iloc[0]
        return self._team_rest(home_id, day, cutoff), self._team_rest(away_id, day, cutoff)

    def _team_rest(self, identity, day, cutoff):
        games = self._games
        games = games.loc[
            ((games["home"] == identity) | (games["away"] == identity))
            & ~games["status"].isin(DID_NOT_PLAY)
        ]
        if games["tipoff"].isna().any():
            return MISSING_REST
        prior = games.loc[games["tipoff"] < cutoff]
        latest = prior.loc[prior["tipoff"] == prior["tipoff"].max()]
        # Do not skip an unverified newer fixture and overstate rest from an older final.
        if len(latest) == 1:
            game = latest.iloc[0]
            if (
                game["status"] == "final"
                and game["tipoff"] < game["completion"] < cutoff
                and game["completion"] <= self._as_of
            ):
                return (day - game["game_day"]).days
        return MISSING_REST
