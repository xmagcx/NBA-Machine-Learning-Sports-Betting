# Team snapshot refresh

Run `python src/Process-Data/Get_Data.py` from the repository root to refresh
`Data/TeamData.sqlite`. The default run checks the configured current season
from its start through today (inclusive), even if later snapshots already
exist. It skips dates with an existing table and never requests future dates.
If today is outside all configured seasons, the default run fetches nothing.

Use `--backfill` to check missing dates before today across configured seasons,
or add `--season 2025-26` (substituting the desired season key) to limit that
backfill. Neither path refreshes a table that already exists. Run one refresh
process at a time.

Each run makes up to three requests per missing date when responses are empty,
with 1–3 second delays between retries and after successful writes. An empty
result does not create a placeholder table; the date remains eligible for the
next run. With `N` missing dates a default run can therefore make up to `3N`
requests. This includes dates the provider may never populate; there is no
cross-run cooldown, per-run date cap, or explicit HTTP timeout. Check the
expected backlog before running frequently or scheduling a broad backfill.
