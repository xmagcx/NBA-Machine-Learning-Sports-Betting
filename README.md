# NBA pregame forecasting

Build and evaluate pregame NBA forecasts for **moneyline** (game winner) and **totals** (over/under). The project includes a historical SQLite pipeline, XGBoost and neural-network trainers, a prediction CLI, and a Flask dashboard. A separate benchmark measures forecast quality without publishing models or changing the database.

**Before predicting:** provide a [verified schedule](docs/nba-rest.md) and compatible models. The bundled schedule has scores but cannot verify when games became final. The bundled XGBoost models do not record their feature order; train and validate replacements instead of inferring their schema. The repository is not a ready-to-run live prediction feed.

## Install

Use Python 3.11. Run commands from the repository root with the virtual environment activated:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`. If activation is unavailable, use the environment's Python directly (`.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Linux/macOS).

## Rebuild data and validate models

1. Rebuild the historical dataset into a **new** SQLite file. The builder refuses an existing `--output-db` path. Do not use the checked-in dataset to reproduce the pregame benchmark: older tables can include game-day statistics.

   ```bash
   python src/Process-Data/Create_Games.py --output-db pregame.sqlite
   ```

2. [Train and verify XGBoost replacements](docs/xgboost-feature-contract.md#roll-out-without-overwriting-legacy-models) using that database and table `dataset_2012-26`. Train both the moneyline and totals models, stage them separately, and validate feature order before installing them. Predictions are refused if either model has no compatible schema. See [XGBoost calibration](docs/xgboost-calibration.md) if using a sidecar; load only trusted, locally generated sidecars.
3. For neural networks, keep each new model with its [preprocessing sidecar](docs/nn-feature-contract.md). It records ordered features, training-only imputation and normalization. Legacy preprocessing is unverified, and some legacy artifacts may not load in the installed Keras version.

### How the historical pipeline works

| Stage | Behavior |
| --- | --- |
| [Team snapshots](docs/team-snapshot-refresh.md) | `Get_Data` collects NBA team statistics and retries missing current-season dates without replacing saved snapshots. |
| [Odds and results](docs/odds-reconciliation.md) | `Get_Odds_Data` uses the SBR feed. New rows require a confirmed final result and quotes. Backfill revisits partial dates without rewriting existing rows. |
| [Pregame joins](docs/pregame-dataset.md) | `Create_Games` uses the exact prior-day snapshot, matches teams by NBA `TEAM_ID`, and reports exclusions by season. It does not fall back to same-day stats. |
| Evaluation | [XGBoost](docs/xgboost-evaluation.md), [logistic regression and neural networks](docs/temporal-preprocessing.md) keep whole dates together across their chronological splits. Validation or calibration data never substitutes for the final holdout; fitted preprocessing uses training rows only. |

Refreshing live inputs contacts the providers. Review the data coverage, request volume and season configuration before running a backfill. Legacy odds do not record when the prices were observed, so they are not a verified pregame market baseline.

```bash
python -m src.Process-Data.Get_Data --backfill --season 2025-26
python -m src.Process-Data.Get_Odds_Data --backfill --season 2025-26
```

## Run a prediction

```bash
python main.py -xgb -odds=fanduel --schedule path/to/verified-schedule.csv
```

- Choose `-xgb`, `-nn`, or `-A` (both). Use `-kc` to display the optional Kelly fraction.
- `-odds` accepts `fanduel`, `draftkings`, `betmgm`, `pointsbet`, `caesars`, `wynn`, or `bet_rivers_ny`. If omitted, the CLI prompts for manual prices and totals.
- `--schedule` supplies a local CSV with tipoff and verified completion data. Missing or ambiguous history stops a prediction instead of guessing rest days. See the [required columns and date rules](docs/nba-rest.md).
- Add `--json` for [versioned machine-readable output](docs/prediction-output.md). It requires a model flag and `-odds` and never prompts. Home and away stay fixed even if the away team is favored; missing prices and EV are `null`. A totals `PUSH` is a forecast that the score equals the line, not a settled win.

### Flask dashboard

```powershell
$env:NBA_SCHEDULE_PATH = 'C:\path\to\verified-schedule.csv'
python -m flask --app Flask.app run
```

On Linux or macOS, set `NBA_SCHEDULE_PATH` with `export`. Flask consumes the same JSON results as the CLI and shows no picks when prediction fails; check the server log for details. See the [dashboard deployment requirements](docs/prediction-output.md#flask-schedule-configuration).

Configure [`RAPIDAPI_KEY`](docs/flask-credentials.md) separately for team and player details. It is not required for the homepage. Never commit the key; revoke any previously exposed key through the provider.

## Benchmark and research

Run the [read-only moneyline benchmark](docs/pregame-signal-benchmark.md) against a freshly rebuilt dataset. The frozen 2024–25 comparison used **1,310 held-out games** and the same games for all variants. Lower log loss and Brier scores are better.

| Moneyline baseline | Accuracy | Log loss | Brier |
| --- | ---: | ---: | ---: |
| Historical home-win rate | 54.58% | 0.690630 | 0.248730 |
| Prior-day scoring-margin differential | 64.96% | **0.623786** | **0.216773** |
| Margin + estimated offensive efficiency | **65.34%** | 0.624070 | 0.216936 |

Estimated offensive efficiency was **not** promoted: accuracy rose slightly, but probability quality worsened. This benchmark does not compare against the production model or the market, and does not demonstrate profitability.

The [research notes](docs/forecasting-research.md) compare public repositories, NBA practitioners, and published studies. Next candidates are pregame Elo for moneyline and measured pace plus possession-based efficiency for totals. Test rest, travel, injuries, and line movement only once historical coverage and pregame availability are verifiable. Use a fresh holdout for decisions informed by this benchmark.

## Test and contribute

```bash
python -m unittest discover -s Tests -v
```

Run tests in the project environment. Use temporary databases, mocked providers and synthetic artifacts for regression tests. Keep feature names and order, chronological splits, and user-visible commands covered when changing training or inference. Keep [data provenance](docs/pregame-dataset.md) and model documentation in sync; do not commit generated secrets, scratch datasets or model replacements as part of an unrelated change.
