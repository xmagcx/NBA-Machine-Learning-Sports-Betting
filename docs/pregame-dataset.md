# Retrospective pregame dataset

`src/Process-Data/Create_Games.py` joins each historical odds row to the cumulative NBA team-stat snapshot whose `DateTo` is exactly one NBA calendar day before the odds row's game date. For example, a game on January 1 uses the December 31 table in `TeamData.sqlite`. The join never uses the game-day snapshot, which may include the game itself, or an older snapshot when the exact prior day is missing.

The builder resolves matchup names to NBA `TEAM_ID`s, then selects the home and away rows by ID, in that order. Snapshot row order and display names do not identify teams. A partial snapshot is usable when each requested ID occurs exactly once. Season aliases handle historical labels, including `Charlotte Bobcats` through 2021–22 (as used by the legacy odds tables), `New Jersey Nets` before Brooklyn, and `Seattle SuperSonics` before Oklahoma City.

The output table and columns are unchanged. `Date` and `Date.1` still record the game date; team-stat values come from the prior-day snapshot.

For each season with odds rows, the builder prints odds, joined, and excluded counts. Exclusions are counted once per odds row: invalid game date, missing prior-day snapshot table, or unusable prior-day snapshot (for example, an unrecognized matchup name or a missing or duplicate requested ID). Seasons without an odds table or with no odds rows are reported separately. Opening games and gaps in historical snapshots can reduce coverage; check these counts before comparing models on rebuilt data.

The live CLI uses the same ID-based snapshot lookup. It skips games without two uniquely identified teams before prompting for odds or passing rows to the models. If none remain, it prints `No games with usable team stats.` and does not run the models.
