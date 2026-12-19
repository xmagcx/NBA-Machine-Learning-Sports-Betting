# Read-only pregame moneyline benchmark

This is an opt-in research command, not a prediction runner. First run `src/Process-Data/Create_Games.py` under the [prior-day dataset contract](pregame-dataset.md), with its output path redirected to a fresh SQLite file outside the checkout. Keep the builder’s per-season join/exclusion output. Do not pass the checked-in SQLite file or an older table: `Date` and `Date.1` both store the game date, so the benchmark cannot prove a rebuild or distinguish prior-day stats from legacy same-day stats. The confirmation flag attests that you regenerated the table.

Then run from the repository root (replace `FRESH_DATASET.sqlite` with the output path):

```sh
./.venv/Scripts/python.exe -B scripts/benchmark_pregame_signals.py --dataset-db FRESH_DATASET.sqlite --dataset-table dataset_2012-26 --confirm-prior-day-rebuild --train-start 2012-10-29 --holdout-start 2024-10-22 --holdout-end 2025-06-22
```

The dates above take the configured start of 2012–13 through the day before the 2024–25 holdout for training, and the configured 2024–25 start through its end, inclusive, for the holdout. Later rows are not used. These boundaries do not establish complete game coverage. Check the fresh join log and reported denominators; earlier date-table existence counts did not verify populated snapshots or usable matchups. `joined` is the count already through the builder, not a count of all scheduled NBA games. `margin_eligible` counts joined rows with a binary home-win label, positive integral prior games played (`GP`) for both teams, and finite scoring-margin values. `common` counts rows every reported variant sees, in both training and holdout, with its share of joined rows. The report also shows how many rows have the additional efficiency inputs.

## What is compared

- **Training home-win rate:** the empirical proportion from the common training rows, with no holdout outcomes used to estimate it.
- **Scoring margin:** logistic regression on home minus away `PLUS_MINUS`. The team API in `config.toml` uses `MeasureType=Base`, `PerMode=PerGame` and `SeasonType=Regular Season`; team plus-minus is average points scored minus points allowed per game, not a possession-normalized rating. `Get_Data.py` fetches cumulative snapshots through `DateTo`; `Create_Games.py` picks exactly the previous calendar day. These are retrospective, regular-season-only aggregates, including for holdout games during the playoffs; they are not a verified archive of API publication timestamps.
- **Scoring margin + estimated offensive efficiency:** adds home minus away points per 100 estimated possessions. The one-sided box-score approximation is `100 × PTS / (FGA − OREB + TOV + 0.44 × FTA)`, computed from season-to-date per-game means in the same prior-day snapshots. A read-only schema check of `TeamData.sqlite` table `2025-04-12` confirmed `GP`, `PLUS_MINUS` and all five box-score inputs; it showed no direct pace, possession count or offensive/defensive rating columns. This approximation is not measured pace or NBA offensive rating; it inherits the snapshot’s rounding, excludes actual play-by-play and uses a fixed free-throw multiplier. Missing, nonfinite or invalid inputs are not imputed. If the columns or a usable interval are absent, the command says so and compares the first two variants on their common scoring-margin rows.

Both regressions use fixed L2 logistic regression (`C=1`, `lbfgs`), with standardization fit on the same training rows as the regressions. No tuning, calibration, holdout-driven feature selection or production artifact writes are performed. If adding model selection later, use strictly chronological validation entirely before this holdout and reserve another later interval if this holdout has already informed decisions. Log loss and Brier score are lower-is-better probability scores; accuracy uses a fixed 0.5 threshold (ties predict home). No model improvement or betting gain is assumed.

## Frozen 2024–25 holdout results

The stable-ID prior-day rebuild yielded 16,981 rows overall. All variants used the same 15,133 training rows and 1,310 holdout rows (of 1,326 odds rows for 2024–25).

| Model | Log loss ↓ | Brier ↓ | Accuracy ↑ |
| --- | ---: | ---: | ---: |
| Training home-win rate | 0.690630 | 0.248730 | 54.58% |
| Scoring-margin differential | 0.623786 | 0.216773 | 64.96% |
| Margin + estimated offensive efficiency | 0.624070 | 0.216936 | 65.34% |

The efficiency approximation improved the fixed-threshold accuracy by 0.38 percentage points but worsened both probability scores. Keep it out of the production recipe on this evidence. Scoring margin is a useful transparent benchmark, not a proven improvement over the existing production model or market odds. Use another untouched period to validate any new feature chosen after seeing these results.

## What is not compared

The historical builder copies rest days from odds rows. The legacy `Add_Days_Rest.py` uses input order, clamps gaps and uses sentinel values, while `Get_Odds_Data.py` uses the collector’s recorded last appearance and a different first-game default. Odds collection can miss dates or matchups. The checked-in 2024-start UTC schedule has no demonstrated full-season completed-game or as-of archive (for example, its first rows lack results). A stored gap of one day or a missing previous game cannot therefore be treated as a verified back-to-back indicator across the training and holdout. Rest/back-to-back needs a complete reconciled prior-game calendar, a defined NBA game-date timezone and explicit coverage before adding that separate ablation.

Odds (including closing lines), injury news and realized lineups are excluded because the needed historical as-of data is not supplied. Odds feed inclusion may still affect sample selection because the historical builder gets matchups and labels from that feed. The script reads only allowlisted pregame stats and the binary `Home-Team-Win` outcome; it opens SQLite with `mode=ro`, prints a report and saves nothing.
