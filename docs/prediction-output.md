# CLI prediction output and Flask deployment

The normal CLI keeps its human-readable output and manual odds flow. To consume predictions in automation, request JSON explicitly:

```sh
python main.py -xgb -odds fanduel --schedule /path/to/verified-schedule.csv --json
```

Use `-nn` for the neural network, or `-A` for both models. JSON mode requires a model flag and `-odds`; it never prompts or falls back to manual input. A missing sportsbook feed, a missing total for an accepted game, or unverifiable rest prevents prediction. A successful run with no matchups having usable team stats returns empty lists for the selected models. Use the exit status and stderr to diagnose failures; stdout is reserved for the success document. `-kc` still controls Kelly output in human mode; Kelly sizing is not in JSON v1.

A successful response is one JSON object, for example:

```json
{
  "version": 1,
  "models": {
    "xgboost": [
      {
        "home_team": "Boston Celtics",
        "away_team": "Atlanta Hawks",
        "winner": "away",
        "home_confidence": 30.0,
        "away_confidence": 70.0,
        "home_team_odds": null,
        "away_team_odds": 100,
        "home_team_ev": null,
        "away_team_ev": 40.0,
        "ou_pick": "PUSH",
        "ou_value": 220.0,
        "ou_confidence": 70.0
      }
    ]
  }
}
```

Only requested model keys (`xgboost`, `nn`) appear. Within each list, accepted games retain input order. The `winner` field is a side, never an instruction to reverse home and away. Confidences are percent values, odds are American moneyline prices, and moneyline EV is per 100 units wagered. Missing odds and their EV are always `null`, independently per side. Totals class `0` is `UNDER`, `1` is `OVER`, and `2` is `PUSH`. `PUSH` predicts equality with the listed line; it is not a settled win and the result includes no totals payout or settlement. Legacy binary NN totals models cannot predict `PUSH`.

## Flask schedule configuration

Set `NBA_SCHEDULE_PATH` in the Flask process environment before starting it, for example `export NBA_SCHEDULE_PATH=/srv/nba/verified-schedule.csv` in a POSIX shell. An absolute local path is recommended; relative paths resolve from the repository root. Flask passes the file to the CLI as `--schedule`. Provide a readable CSV with `Home Team`, `Away Team`, `Date`, `Status`, and `Completed UTC`, including the target matchups and verified prior completed games, marked `Final` with timezone-qualified completion timestamps. If the variable is unset, the CLI uses its bundled schedule, which may lack verified history and cannot substitute for it.

Flask uses its own Python interpreter, runs from the repository root, and allows at most 60 seconds per sportsbook invocation. An unsuccessful child, timeout, or invalid response yields no predictions for that sportsbook and a server warning; it does not fall back to text parsing or fabricated picks. Deployment still requires compatible model artifacts, the existing live providers, and verified schedule data. Player-data API credential configuration is independent of this setting.
