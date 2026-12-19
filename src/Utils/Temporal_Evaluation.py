"""Chronological, whole-game-date partitions for trainer evaluation."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def sort_by_game_date(frame, column):
    """Stable-sort rows and return their calendar game dates, not timestamps."""
    if column not in frame:
        raise ValueError(f"Missing required {column} column.")

    text = frame[column].astype("string").str.strip()
    iso_shape = text.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ].+)?", na=False)
    parsed = pd.to_datetime(text, format="ISO8601", errors="coerce", utc=True)
    if not iso_shape.all() or parsed.isna().any():
        raise ValueError(f"{column} contains missing or invalid game dates.")

    # The date written in the source identifies the game day, even for timestamps
    # with offsets. UTC parsing above validates the timestamp without changing it.
    days = text.str[:10].to_numpy(dtype="datetime64[D]")
    order = np.argsort(days, kind="stable")
    return frame.iloc[order], days[order]


def _date_boundaries(sorted_days):
    """Map date-group offsets to row offsets (including the exclusive end)."""
    changes = np.flatnonzero(sorted_days[1:] != sorted_days[:-1]) + 1
    return np.r_[0, changes, len(sorted_days)] if len(sorted_days) else np.array([0])


def evaluation_slices(sorted_days, n_splits, calibrate):
    """Return contiguous row slices for fit, validation, calibration, and test."""
    if n_splits < 2:
        raise ValueError("--splits must be at least 2.")

    boundaries = _date_boundaries(sorted_days)
    date_count = len(boundaries) - 1
    min_fit = n_splits + 1
    min_dates = min_fit + 2 + int(calibrate)
    if date_count < min_dates:
        mode = "with" if calibrate else "without"
        raise ValueError(
            f"Need at least {min_dates} distinct game dates for {n_splits} CV splits "
            f"{mode} calibration; found {date_count}."
        )

    def reserve_tail(end, minimum_left):
        # Round 10% of the remaining dates up, but leave enough for earlier roles.
        return end - min((end + 9) // 10, end - minimum_left)

    test_start = reserve_tail(date_count, min_fit + 1 + int(calibrate))
    calib_start = reserve_tail(test_start, min_fit + 1) if calibrate else test_start
    val_start = reserve_tail(calib_start, min_fit)
    fit_end, val_end, calib_end = boundaries[[val_start, calib_start, test_start]]
    return (
        slice(0, fit_end),
        slice(fit_end, val_end),
        slice(val_end, calib_end) if calibrate else None,
        slice(calib_end, len(sorted_days)),
    )


def walk_forward_slices(sorted_days, n_splits):
    """Run expanding-window CV on distinct dates, then map back to rows."""
    boundaries = _date_boundaries(sorted_days)
    splitter = TimeSeriesSplit(n_splits=n_splits)
    for train, validation in splitter.split(boundaries[:-1]):
        yield (
            slice(boundaries[train[0]], boundaries[train[-1] + 1]),
            slice(boundaries[validation[0]], boundaries[validation[-1] + 1]),
        )
