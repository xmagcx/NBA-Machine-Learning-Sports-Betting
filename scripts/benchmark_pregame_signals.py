"""Opt-in moneyline holdout experiment; never builds datasets or saves models."""

import argparse
import math
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SIDES = ("", ".1")
BASE_COLUMNS = ("Date", "Date.1", "Home-Team-Win", "PLUS_MINUS", "PLUS_MINUS.1", "GP", "GP.1")
BOX_SCORE = ("PTS", "FGA", "OREB", "TOV", "FTA")
EFFICIENCY_COLUMNS = tuple(stat + side for side in SIDES for stat in BOX_SCORE)


def iso_date(value):
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    except (TypeError, ValueError):
        pass
    raise ValueError(f"expected YYYY-MM-DD, got {value!r}")


def cli_date(value):
    try:
        return iso_date(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def estimated_offensive_efficiency(row, side):
    pts, fga, oreb, tov, fta = (number(row[stat + side]) for stat in BOX_SCORE)
    if not all(value >= 0 for value in (pts, fga, oreb, tov, fta)) or fga <= 0 or oreb > fga:
        return math.nan
    possessions = fga - oreb + tov + 0.44 * fta
    return 100 * pts / possessions if possessions > 0 else math.nan


def load_intervals(args):
    intervals = {"Train": [], "Holdout": []}
    joined = dict.fromkeys(intervals, 0)
    uri = args.dataset_db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        con.row_factory = sqlite3.Row
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                           (args.dataset_table,)).fetchone():
            raise ValueError(f"Dataset table not found: {args.dataset_table!r}.")
        table = identifier(args.dataset_table)
        available = {row["name"] for row in con.execute(f"PRAGMA table_info({table})")}
        missing = sorted(set(BASE_COLUMNS) - available)
        if missing:
            raise ValueError("Missing required source columns: " + ", ".join(missing) + ".")
        missing_efficiency = sorted(set(EFFICIENCY_COLUMNS) - available)
        columns = BASE_COLUMNS if missing_efficiency else BASE_COLUMNS + EFFICIENCY_COLUMNS
        selection = ", ".join(map(identifier, columns))
        for row in con.execute(f'SELECT {selection} FROM {table} ORDER BY "Date"'):
            day = iso_date(row["Date"])
            if not args.train_start <= day <= args.holdout_end:
                continue
            if row["Date.1"] != row["Date"]:
                raise ValueError(f"Home and away game dates disagree on {day}.")
            split = "Train" if day < args.holdout_start else "Holdout"
            joined[split] += 1
            label = number(row["Home-Team-Win"])
            margin = number(row["PLUS_MINUS"]) - number(row["PLUS_MINUS.1"])
            gp = (number(row["GP" + side]) for side in SIDES)
            if label not in (0, 1) or not math.isfinite(margin) or not all(
                value > 0 and value.is_integer() for value in gp
            ):
                continue
            efficiency = math.nan
            if not missing_efficiency:
                home, away = (estimated_offensive_efficiency(row, side) for side in SIDES)
                efficiency = home - away
            intervals[split].append((int(label), margin, efficiency))
    return joined, intervals, missing_efficiency


def metrics(name, y, p):
    return (f"{name} log_loss={log_loss(y, p, labels=[0, 1]):.6f} "
            f"brier={brier_score_loss(y, p):.6f} accuracy={accuracy_score(y, p >= 0.5):.6f}")


def benchmark(args):
    joined, eligible, missing = load_intervals(args)
    for split, rows in eligible.items():
        if not rows:
            raise ValueError(f"No eligible scoring-margin rows in {split.lower()}.")
    complete = {split: [row for row in rows if math.isfinite(row[2])]
                for split, rows in eligible.items()}
    if missing:
        efficiency_note = "Estimated offensive efficiency excluded: missing source columns: " + ", ".join(missing)
    elif not all(complete.values()):
        efficiency_note = "Estimated offensive efficiency excluded: no eligible rows in at least one interval."
    else:
        efficiency_note = "Efficiency signal: estimated offensive points per 100 box-score possessions (home minus away)."
    use_efficiency = not missing and all(complete.values())
    common = complete if use_efficiency else eligible
    train, holdout = (np.asarray(common[split]) for split in ("Train", "Holdout"))
    y_train, y_holdout = train[:, 0], holdout[:, 0]
    if np.unique(y_train).size != 2:
        raise ValueError("Common training rows must contain both home wins and home losses.")

    report = [f"Dataset: {args.dataset_db.resolve()} | table: {args.dataset_table}"]
    windows = {"Train": f"[{args.train_start}, {args.holdout_start})",
               "Holdout": f"[{args.holdout_start}, {args.holdout_end}]"}
    for split in common:
        report.append(f"{split} {windows[split]}: joined={joined[split]} "
                      f"margin_eligible={len(eligible[split])} common={len(common[split])} "
                      f"({len(common[split]) / joined[split]:.1%} of joined); "
                      f"efficiency_eligible={len(complete[split]) if not missing else 'unavailable'}")
    report.extend([
        efficiency_note,
        "Rest/back-to-back excluded: stored rest is not verified against a complete as-of game calendar.",
        "Odds/closing lines, injuries, realized lineups and current-game scores are not model inputs.",
        "Fixed logistic regression (C=1, lbfgs, L2); scaling and fitting use training rows only.",
    ])
    rate = y_train.mean()
    report.extend([f"Training home-win rate: {rate:.6f}",
                   metrics("home-win-rate", y_holdout, np.full(len(holdout), rate))])
    variants = [("scoring-margin", 2)]
    if use_efficiency:
        variants.append(("scoring-margin+estimated-offensive-efficiency", 3))
    for name, end in variants:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="lbfgs", penalty="l2"))
        model.fit(train[:, 1:end], y_train)
        lr = model.named_steps["logisticregression"]
        coefficients = ", ".join(f"{coef:.6f}" for coef in lr.coef_[0])
        report.append(f"Fit {name}: intercept={lr.intercept_[0]:.6f}, standardized coefficients=[{coefficients}]")
        report.append(metrics(name, y_holdout, model.predict_proba(holdout[:, 1:end])[:, 1]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-db", type=Path, required=True, help="Freshly rebuilt SQLite input (opened read-only).")
    parser.add_argument("--dataset-table", required=True, help="Table written by the prior-day historical builder.")
    parser.add_argument("--confirm-prior-day-rebuild", action="store_true", required=True,
                        help="Confirm that this input was regenerated under the prior-day contract, not a legacy table.")
    parser.add_argument("--train-start", type=cli_date, required=True, help="First training date, inclusive (YYYY-MM-DD).")
    parser.add_argument("--holdout-start", type=cli_date, required=True,
                        help="First holdout date, inclusive; training ends before this date (YYYY-MM-DD).")
    parser.add_argument("--holdout-end", type=cli_date, required=True, help="Last holdout date, inclusive (YYYY-MM-DD).")
    args = parser.parse_args()
    if not args.train_start < args.holdout_start <= args.holdout_end:
        parser.error("dates must satisfy train-start < holdout-start <= holdout-end")
    try:
        report = benchmark(args)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.error(str(exc))
    print("\n".join(report))


if __name__ == "__main__":
    main()
