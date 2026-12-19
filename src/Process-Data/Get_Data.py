import argparse
import os
import random
import sqlite3
from contextlib import closing
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import toml

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(1, os.fspath(BASE_DIR))

from src.Utils.tools import get_json_data, to_data_frame  # noqa: E402

CONFIG_PATH = BASE_DIR / "config.toml"
DB_PATH = BASE_DIR / "Data" / "TeamData.sqlite"
MIN_DELAY_SECONDS = 1
MAX_DELAY_SECONDS = 3
MAX_RETRIES = 3


def load_config():
    return toml.load(CONFIG_PATH)


def iter_dates(start_date, end_date):
    date_pointer = start_date
    while date_pointer <= end_date:
        yield date_pointer
        date_pointer += timedelta(days=1)


def select_current_season(config, today):
    for season_key, value in config["get-data"].items():
        start_date = datetime.strptime(value["start_date"], "%Y-%m-%d").date()
        end_date = datetime.strptime(value["end_date"], "%Y-%m-%d").date()
        if start_date <= today <= end_date:
            return season_key, value, start_date, end_date
    return None, None, None, None


def get_table_dates(con):
    table_dates = []
    cursor = con.execute("SELECT name FROM sqlite_master WHERE type='table'")
    for (name,) in cursor.fetchall():
        try:
            table_dates.append(datetime.strptime(name, "%Y-%m-%d").date())
        except ValueError:
            continue
    return table_dates


def fetch_data(url, date_pointer, start_year, season_key):
    for attempt in range(1, MAX_RETRIES + 1):
        raw_data = get_json_data(
            url.format(date_pointer.month, date_pointer.day, start_year, date_pointer.year, season_key)
        )
        df = to_data_frame(raw_data)
        if not df.empty:
            return df
        if attempt < MAX_RETRIES:
            time.sleep(MIN_DELAY_SECONDS + random.random() * (MAX_DELAY_SECONDS - MIN_DELAY_SECONDS))
    return pd.DataFrame(data={})


def get_missing_dates(start_date, end_date, existing_dates):
    return [
        date_pointer
        for date_pointer in iter_dates(start_date, end_date)
        if date_pointer not in existing_dates
    ]


def fetch_missing_dates(con, url, season_key, value, existing_dates, missing_dates):
    for date_pointer in missing_dates:
        print("Getting data:", date_pointer)
        df = fetch_data(url, date_pointer, value["start_year"], season_key)
        if df.empty:
            print("No data returned for:", date_pointer)
            continue

        table_name = date_pointer.strftime("%Y-%m-%d")
        df["Date"] = table_name
        df.to_sql(table_name, con, if_exists="fail", index=False)
        existing_dates.add(date_pointer)

        time.sleep(random.randint(MIN_DELAY_SECONDS, MAX_DELAY_SECONDS))


def backfill_season(con, url, season_key, value, existing_dates, today):
    start_date = datetime.strptime(value["start_date"], "%Y-%m-%d").date()
    end_date = datetime.strptime(value["end_date"], "%Y-%m-%d").date()
    fetch_end = min(today - timedelta(days=1), end_date)
    missing_dates = get_missing_dates(start_date, fetch_end, existing_dates)

    if not missing_dates:
        print(f"No missing dates for season {season_key}.")
        return

    print(f"Backfilling {len(missing_dates)} dates for season {season_key}.")
    fetch_missing_dates(con, url, season_key, value, existing_dates, missing_dates)


def main(config=None, db_path=DB_PATH, today=None, backfill=False, season=None):
    if config is None:
        config = load_config()
    url = config["data_url"]
    if today is None:
        today = datetime.today().date()

    with closing(sqlite3.connect(db_path)) as con, con:
        existing_dates = set(get_table_dates(con))
        if backfill:
            season_items = config["get-data"].items()
            if season:
                season_items = [
                    (key, value) for key, value in season_items if key == season
                ]
                if not season_items:
                    print("Season not found in config:", season)
                    return

            for season_key, value in season_items:
                backfill_season(con, url, season_key, value, existing_dates, today)
            return

        season_key, value, start_date, end_date = select_current_season(config, today)
        if not season_key:
            print("No current season found for today:", today)
            return

        fetch_end = min(today, end_date)
        missing_dates = get_missing_dates(start_date, fetch_end, existing_dates)
        if not missing_dates:
            print("No new dates to fetch. Latest date:", fetch_end)
            return

        fetch_missing_dates(con, url, season_key, value, existing_dates, missing_dates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch missing NBA team stats snapshots for the current season through today."
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Fetch missing dates before today for seasons in config.toml.",
    )
    parser.add_argument(
        "--season",
        help="Limit backfill to a single season key (e.g. 2025-26).",
    )
    args = parser.parse_args()
    main(backfill=args.backfill, season=args.season)
