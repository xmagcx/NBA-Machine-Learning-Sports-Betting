# Which NBA signals are worth testing next?

**Use prior-day scoring margin as the transparent moneyline benchmark.** In the first [frozen holdout](pregame-signal-benchmark.md), adding estimated offensive efficiency increased threshold accuracy slightly but did not improve probability scores. Do not promote it on that result. This is a comparison among research baselines, not evidence of an edge over a sportsbook or the shipped models.

## What public implementations and practitioners add

| Source | Transfer to this project | Caveat |
| --- | --- | --- |
| [FiveThirtyEight historical NBA Elo](https://github.com/fivethirtyeight/data/tree/master/nba-elo) | Keep separate entering-game and postgame ratings. Test pregame Elo with home-court and season reversion as its own challenger. | Update only after a final result is known. Respect neutral venues and season boundaries. The public archive is a reference, not a live feed. |
| [pbpstats](https://github.com/dblackrun/pbpstats) | Derive possessions, lineups and shot profiles. For totals, compare projected possessions and offense/defense per 100 possessions with a simple recent-scoring baseline. | Play-by-play for the game being predicted is unavailable at prediction time. Check provider coverage and validate parsed possessions before computing trailing features. Estimated box-score efficiency is not the same signal as measured pace. |
| [Action Network NBA projections](https://www.actionnetwork.com/nba/projections) and its [NBA.com guide](https://www.nba.com/nbabet/how-to-bet-on-basketball-8-profitable-nba-tips-for-2021) | Test recent form, opponent offense/defense, court advantage, rest, and player availability/expected minutes. Keep projected scoring pace separate from efficiency. | These are publicly documented practitioner approaches, not evidence that a feature improves this project or adds information beyond the market. The guide’s closing-line discussion is a diagnostic, not a pregame input for an earlier forecast. |
| [NBA travel and circadian study](https://pubmed.ncbi.nlm.nih.gov/35980109/) | Once rest is reliable, add distance from the previous venue, time-zone changes and density of recent games in separate ablations. | The study is observational. Do not hard-code a universal adjustment from its estimates. |
| [Walsh and Joshi's public experiment](https://github.com/conorwalsh99/ml-for-sports-betting) | Evaluate probability forecasts with log loss, Brier score and calibration, not just accuracy. | The authors document a [corrigendum](https://doi.org/10.1016/j.mlwa.2025.100627) after implementation errors. Do not transfer the original reported returns to this project. |

## What data to collect before adding a feature

1. **Games and venues:** Reconcile a stable game ID, scheduled tipoff UTC, venue/neutral status, and final result with a known completion or observation time. This makes Elo, rest, back-to-backs, games in the last seven days and previous-venue travel verifiable. Do not fill unknown rest with an opener default and call it observed.
2. **Availability:** Archive timestamped [official NBA injury reports](https://www.nba.com/players/injury-report). Join the most recent reported status before the forecast cutoff, with previously estimated player impact, expected minutes and replacement availability. Separate “no report” from “no injuries”; never use actual starters or minutes retrospectively.
3. **Markets:** Capture bookmaker, market, line, price, and observation time. For moneyline, compare with a two-sided no-vig baseline from the same cutoff. For totals, compare the exact point line and treat a push as a distinct outcome. Use opening-to-cutoff movement only from timestamps at or before the prediction time; reserve later closing prices for a separate diagnostic. [The Odds API documentation](https://the-odds-api.com/liveapi/guides/v4/) describes historical snapshots; verify coverage and terms before choosing any provider. The checked-in odds history is not a verified as-of archive.

## Promotion rule

- Freeze a prediction cutoff, eligible game population, and split boundaries before looking at results. Use earlier whole dates for model selection and calibrate on separate later dates; reserve another untouched interval after the 2024–25 benchmark informed decisions.
- Compare the unchanged baseline, each added signal on identical rows, and the combined recipe. Publish row counts and exclusions so added data does not create a misleading comparison through sample selection.
- For moneyline compare log loss, Brier score, reliability by probability bin, and accuracy. For totals add absolute points error and three-way probabilities at the offered line, including pushes. If forecasting for multiple tipoff horizons, report a separate comparison per horizon.
- Do not promote a feature solely because it raises accuracy or a simulated return. For betting comparisons, use prices that were actually available, account for pushes, and report sample size and uncertainty. No profitability claim is made by this benchmark.
