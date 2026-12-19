# Verified schedule loader

Status: in progress.

Objective: add `load_scheduled.py` to generate `verified-scheduled.csv` from the NBA live scoreboard endpoint documented at https://github.com/swar/nba_api/blob/master/docs/nba_api/live/endpoints/scoreboard.md.

## Problem

`main.py --schedule` and Flask require a completion-aware CSV with `Home Team`, `Away Team`, `Date`, `Status`, and `Completed UTC`. The bundled `Data/nba-2026-UTC.csv` only has a `Result` column and cannot prove when a game became final.

## Why

The NBA live scoreboard exposes game tipoff (`gameTimeUTC`), status (`gameStatus` 1/2/3 and `gameStatusText`), and full team names for the current game day. The loader must turn that feed into schema-compatible rows without inventing completion times and merge observations over time so rest history accumulates.

## Scope

- In scope: `load_scheduled.py`, `Tests/test_load_scheduled.py`, documentation in `docs/nba-rest.md`.
- Out of scope: live prediction changes, historical season backfill, committing a generated data CSV, and unrelated uncommitted changes in the worktree.

## Constraints

- Only the documented live scoreboard URL is used; no new Python dependency (use `requests`, already used by the repository).
- `Date` is UTC ISO 8601 from `gameTimeUTC`.
- `Completed UTC` is the UTC observation time when a `gameStatus: 3` game is seen as final; it is blank for non-final or unverifiable rows. Completion is never inferred from scores.
- Statuses map to `Scheduled`, `In Progress`, `Final`, `Postponed`, or `Cancelled`; unknown/missing status, tipoff, team names, or unresolved team identities skip the row with a warning.
- Existing output rows are preserved and merged by game ID (fixture fallback when the stored row has no game ID). A stored `Final` row is never downgraded.
- Fetch, JSON, or existing-CSV validation failures exit non-zero and leave the existing output untouched; writes are atomic.
- Technical artifacts remain in English.

## TDD

No explicit project or session TDD configuration was found. Functional `unittest` coverage with mocked providers and synthetic payloads is required.

## Tasks

- [ ] T1 — Implement `load_scheduled.py`: fetch, map, validate, merge, atomic write, CLI.
- [ ] T2 — Add `Tests/test_load_scheduled.py` covering status mapping, completion semantics, skipping invalid rows, merge/dedupe, atomic/error behavior, and `main.load_schedule` + `ScheduleRest` compatibility.
- [ ] T3 — Document the loader, its daily-history behavior, and `Completed UTC` observation semantics in `docs/nba-rest.md`.
- [ ] T4 — Run focused and full unittest suites, read back the diff, and commit the work unit.

## Route

- T1–T3: delegated writer (writer trigger: implementation touches 2+ non-trivial files).
- T4: orchestrator verification and commit.

## Checks

- `.venv\Scripts\python.exe -m unittest discover -s Tests -p "test_load_scheduled.py" -v`
- `.venv\Scripts\python.exe -m unittest discover -s Tests -v`

## Progress

- T1–T3 delegated to writer; no code written yet.
