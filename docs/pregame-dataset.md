# Retrospective pregame dataset

`src/Process-Data/Create_Games.py` joins each historical odds row to the cumulative NBA team-stat snapshot whose `DateTo` is exactly one NBA calendar day before the odds row's game date. For example, a game on January 1 uses the December 31 table in `TeamData.sqlite`. The join never uses the game-day snapshot, which may include the game itself, or an older snapshot when the exact prior day is missing.

The output table and columns are unchanged. `Date` and `Date.1` still record the game date; team-stat values come from the prior-day snapshot.

For each season with odds rows, the builder prints odds, joined, and excluded counts. Exclusions are counted once per odds row: invalid game date, missing prior-day snapshot table, or unusable prior-day snapshot (not 30 rows or a team missing from the season's team map). Seasons without an odds table or with no odds rows are reported separately. Opening games and gaps in historical snapshots can reduce coverage; check these counts before comparing models on rebuilt data.
