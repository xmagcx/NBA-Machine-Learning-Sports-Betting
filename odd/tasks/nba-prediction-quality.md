# NBA prediction quality
Status: audit and research in progress.
Scope: existing NBA pipeline and pregame forecasting.

## Specs
S1. "1 necesito que revises el proyecto y puedas corregir todos los problemas que detectes"
S2. "2 me gustaria que actualicemos el proceso para considerar otros elementos que puedan mejorar la precision en la prediccion, investiga a profundidad el tema en repositorios de github publicos y adicionalmente es expertos de apuestas de nba para determinar que otros factores podemos incluir"

## Tasks
- T1 — S1 — Pipeline audit, baseline reproduction and Windows SQLite connection fix — verified (L3–L4); commit: pending
- T2 — S2 — Public repository and NBA practitioner research — complete (L2); commit: pending
- T3 — S1 — Prevent retrospective same-date stats leakage and report historical join coverage — commit: pending
- T4 — S1 — Resolve teams by stable identity and preserve one prediction per accepted game — commit: pending
- T5 — S1 — Align ordered features and validate model/preprocessing artifacts — commit: pending
- T6 — S1 — Separate chronological training, validation, calibration and test — commit: pending
- T7 — S1 — Repair schedule/results reconciliation, rest, pushes, CLI/Flask integration and credential configuration — commit: pending
- T8 — S2 — Evaluate and integrate supported pregame signals — commit: pending

## Log
L1. 1 necesito que revises el proyecto y puedas corregir todos los problemas que detectes 2 me gustaria que actualicemos el proceso para considerar otros elementos que puedan mejorar la precision en la prediccion, investiga a profundidad el tema en repositorios de github publicos y adicionalmente es expertos de apuestas de nba para determinar que otros factores podemos incluir

L2. Research evidence for T2 (hypotheses, not validated improvements):
- [FiveThirtyEight historical Elo](https://github.com/fivethirtyeight/data/tree/master/nba-elo) separates entering and postgame ratings (`elo_i` vs `elo_n`) and provides a location-aware forecast. Use its pregame design as the reference for a transparent strength baseline; update ratings only after final scores.
- [pbpstats](https://github.com/dblackrun/pbpstats) constructs possession-level records and on-court lineups from play-by-play. This supports trailing pace, efficiency and lineup-adjusted player impact; ingest only completed prior games and measure source coverage before depending on it.
- [Action Network NBA projections](https://www.actionnetwork.com/nba/projections) document practitioner use of recent play, offense/defense, player value, injuries, court advantage and rest. Its [NBA.com guide](https://www.nba.com/nbabet/how-to-bet-on-basketball-8-profitable-nba-tips-for-2021) also treats pace and efficiency as distinct drivers of totals and describes how later lines incorporate news. These are practitioner hypotheses, not quantified gains for this repo.
- [NBA injury reports](https://www.nba.com/players/injury-report) update during the day: match the latest report issued before the prediction cutoff with historical player impact and projected minutes. Never substitute actual lineup or minutes from the game. Check archival coverage and distinguish missing reports from no injuries.
- [NBA travel study](https://pubmed.ncbi.nlm.nih.gov/35980109/) uses 2014–18 data; test distance, time-zone shift and congestion after rest, without assuming causal effects or fixed adjustments across seasons.
- [Walsh and Joshi's public implementation](https://github.com/conorwalsh99/ml-for-sports-betting) documents a corrigendum after implementation errors. Compare log loss, Brier and calibration as well as accuracy; do not reuse the original ROI claims.

Evaluation design: first compare existing features, pregame Elo and season-to-date/trailing pace, offense and defense. Add rest/congestion, availability and market information as separate ablations with identical chronological splits and common game coverage. For totals compare raw points error with the offered total, and evaluate over/under at that exact line with pushes reported separately. Only use market snapshots observed at or before the same cutoff for both training and comparison; closing odds can be a later diagnostic, not a feature for an earlier forecast. Add a no-vig moneyline benchmark when both sides are available. Keep calibration separate from model selection and the final holdout.

L3. Static audit (`mxutiqb1-1-j0v3`): `config.toml:1`, `Get_Data.py:56–93`, and `Create_Games.py:139–174` permit same-date retrospective leakage. `Create_Games.py:83–96` and `main.py:68–79` key teams by row position. Current totals training puts `OU` before rest; `XGBoost_Runner.py:142–154` puts it after rest; `scripts/check_feature_alignment.py:119–129` compares sets instead of ordered inputs. NN/logistic median imputation happens before splitting; XGBoost shares calibration and early-stopping data and does not constrain inference to the best round. Odds history lacks observed timestamps and can leave unseen games on dates with partial rows. CLI rest uses naïve timestamps, skipped teams can misalign prediction rows, and Flask parses winner-first text as home-first. Both runners display pushes as over. Audit also found a hard-coded credential, not copied here; external revocation must be performed by the credential owner. These static findings do not measure affected SQLite rows or establish the schema of legacy artifacts. Started `python -B -m unittest discover -s Tests -v` (job-1).

L4. System Python failed to import NumPy's masked-array module (13 passing, 3 import errors). Existing `.venv` loaded the stack and reproduced three Windows `WinError 32` SQLite locks (29 passing). Closing only fixture connections fixed one; explicit production closure fixed the other two. `sqlite3.Connection` context management controls transactions, not connection lifetime, so keep transaction contexts inside `closing(...)`. Existing `.venv` suite: 32 passed with `ResourceWarning` escalated; `git diff --check` passed.
