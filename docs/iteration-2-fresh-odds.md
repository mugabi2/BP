# Iteration 2: fixture-linked fresh odds

## What exists today

The V1 production design has two independent paths:

1. `run_collector.py` starts the historical result scraper once per day. The PostgreSQL backend creates and writes `seasons` and `match_results`.
2. `collect_odds.py` uses the local browser profile and writes odds snapshots and a latest-value file under `data/odds`. Odds are not stored in PostgreSQL. The latest file is deduplicated by home/away team and the training code joins it by team names.
3. The Streamlit app reads the existing model bundle and local result/odds files. Its N-2 rule is implemented: target matchday N uses completed results through N-2.
4. The existing model bundle contains 64 numeric features. It uses season aggregates, table/team aggregates, five-match form, 1X2 odds, BTTS odds, and derived implied probabilities.

The V1 odds join has no season-aware fixture key, so a repeated pairing can receive an unrelated static price. PostgreSQL contains no auditable odds history. Those are the problems this iteration replaces.

Production database inspection over SSH was attempted read-only on 2026-12-28, but the VPS rejected the available non-interactive authentication. Repository code confirms `seasons` and `match_results`; the preflight inventory below must be reviewed on the VPS before migration.

## V2 architecture

- A fixture ID is a deterministic SHA-256 key over league, season, matchday, home team, and away team. Team names alone are never used as the identity.
- `fixtures` is the parent record. `odds_snapshots` and `match_results` both reference its fixture ID.
- The collector writes a snapshot only when the supported odds or capture phase changes. A unique capture key also makes retrying the same scrape idempotent.
- Capture phase is explicit. Only a visible positive `Starts in:` label is classified as `pre_match`; ambiguous time labels remain `unknown` and are excluded from training.
- The result collector polls eligible matchdays through N-2 and rotates retries across unresolved groups. PostgreSQL calculates BTTS for results with an exact fixture key.
- `v2_training_dataset` selects the last pre-match snapshot with BTTS and 1X2 prices observed before the result. O/U prices may be missing. The view draws prices exclusively from the active `odds_snapshots` table.
- `src.train_btts_v2` uses V2 targets and odds while allowing archived V1 results to contribute to the existing historical-statistics calculation. It writes to `training-output/v2-latest-candidate`, including `existing_model_comparison.csv` scored on the identical chronological holdout; it does not replace `models/btts_model.joblib`.

## Tables and migration behavior

`migrations/001_fresh_odds_up.sql` runs in one transaction and takes an advisory lock. It archives only the collection tables that the V2 schema replaces:

- `seasons` -> `v1_seasons`
- `match_results` -> `v1_match_results`

The migration creates `seasons`, `fixtures`, `odds_snapshots`, `match_results`, and `collection_runs`. If another relation occupies one of these new names or an archive destination, the migration aborts for schema review.

The rollback migration does not delete V2 rows. It moves active V2 tables to `rollback_v2_*` and restores the `v1_*` tables to their original names.

## Feature compatibility report

| Requested capability | Existing 64-feature model | Iteration 2 status |
|---|---|---|
| Home/away identity | Stored as tracking columns | Encoded with separate home and away indicators |
| Head-to-head | Outside the 64-feature bundle | Last ten available meetings |
| Recent form, 5 matches | Implemented for points/W/D/L | Preserved in shared training builder |
| Recent form, 10 matches | Outside the 64-feature bundle | Points, goals and scoring/conceding rates across ten eligible matches |
| Scoring/conceding | Season-to-date aggregate rates and averages | Existing aggregates plus home and away venue splits |
| Previous-season history | Existing features filter to the target season | Aggregates from previously available V1 and V2 results |
| Season/matchday statistics | Season aggregates and N-2 cutoff implemented | Preserved |
| BTTS odds | Implemented | Collected and fixture-linked |
| 1X2 odds | Implemented | Collected and fixture-linked |
| O/U 1.5, 2.5, 3.5 | Outside the 64-feature bundle | Stored and available as nullable V2 inputs |

V2 training and the live candidate CLI both call `build_fresh_feature_table`. The builder enforces the N-2 target-season cutoff and uses results observed by the selected odds capture time. The Streamlit app continues to use the preserved model bundle.

## Test and validation commands

From the repository:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q src collect_fresh.py run_fresh_collector.py
git diff --check
```

Rehearse the PostgreSQL migration against a restored backup on a disposable PostgreSQL instance before applying it to production. With `psql`, `createdb`, and `pg_restore` pointed at that instance, run the following.

```bash
createdb bp_iteration2_rehearsal
pg_restore --exit-on-error --no-owner --no-privileges -d bp_iteration2_rehearsal /path/to/pre-cutover.dump
psql -v ON_ERROR_STOP=1 -d bp_iteration2_rehearsal -f migrations/001_fresh_odds_up.sql
psql -v ON_ERROR_STOP=1 -d bp_iteration2_rehearsal -f migrations/verify_fresh_odds.sql
psql -v ON_ERROR_STOP=1 -d bp_iteration2_rehearsal -f migrations/001_fresh_odds_down.sql
psql -v ON_ERROR_STOP=1 -d bp_iteration2_rehearsal -c 'SELECT count(*) FROM seasons; SELECT count(*) FROM match_results;'
```

Run `migrations/verify_fresh_odds.sql` after cutover. It checks table counts, duplicate fixture identities, orphan/mismatched results, snapshot coverage, missing labels, leakage, and training coverage.

## Safe VPS deployment to `/opt/bp`

Run these checks while the legacy collector is still running. If `git status --short` returns changes, review them before switching branches.

```bash
cd /opt/bp
git status --short
mkdir -p /opt/bp/backups
chmod 700 /opt/bp/backups
git rev-parse HEAD > /opt/bp/backups/pre-iteration2-commit
git fetch origin
git switch codex/iteration-2-fresh-odds
git pull --ff-only origin codex/iteration-2-fresh-odds

docker compose config --quiet
docker compose --profile v2-training build collector trainer-v2
docker compose run --rm --no-deps collector python collect_fresh.py --dry-run

docker compose exec -T postgres sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT schemaname, tablename FROM pg_tables WHERE schemaname = current_schema() ORDER BY tablename"'
```

Confirm that several dry runs identify the visible season and matchday, report `phase=pre_match`, and find the expected ten fixtures with complete core prices. Check O/U coverage where the market is available. If the dry run cannot establish those facts, leave the legacy service running. Inventory external jobs before cutover, including Windows Task Scheduler if odds capture still runs there.

```bash
systemctl list-timers --all | grep -Ei 'bp|betpawa|collect'
systemctl list-unit-files | grep -Ei 'bp|betpawa|collect'
crontab -l
grep -R -nE 'collect_(virtuals|odds)|run_collector' /etc/cron.d /etc/systemd/system 2>/dev/null
```

Create an initial custom-format dump with the commands below and rehearse the upgrade and rollback against a restored copy. Once the rehearsal and dry runs pass, pause the identified legacy writers. Record their prior state so rollback restores the correct schedules. If installed, stop `bp-training.timer` and wait for `bp-training.service` to finish. The legacy trainer reads static odds and must stay paused while the plain table names point to V2 data.

```bash
cd /opt/bp
umask 077
backup=/opt/bp/backups/bp_pre_fresh_odds_$(date -u +%Y%m%dT%H%M%SZ).dump
docker compose exec -T postgres sh -lc 'exec pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > "$backup" &&
  test -s "$backup" && docker compose exec -T postgres pg_restore --list < "$backup"
```

For cutover, stop the Compose collector and repeat the dump command to capture any changes since rehearsal. Record counts for both legacy tables and compare them with the archived counts after migration.

```bash
docker compose stop collector
# Repeat and verify the backup command above before continuing.
docker compose exec -T postgres sh -lc 'exec psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' <<'SQL'
SELECT 'seasons' AS table_name, count(*) FROM seasons
UNION ALL SELECT 'match_results', count(*) FROM match_results;
SQL
docker compose exec -T postgres sh -lc 'exec psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' < migrations/001_fresh_odds_up.sql &&
  docker compose up -d --no-deps collector
docker compose logs --tail=100 -f collector
```

Use Ctrl+C to exit the log follower without stopping the service. Once a captured matchday advances to the N-2 result cutoff, run the verification SQL. Compare archived counts and confirm ten fixtures where expected, complete pre-match odds, exact result joins, and zero invalid training rows. Permanently disable only the legacy jobs you identified once V2 passes these checks. If validation fails, use the rollback procedure.

```bash
docker compose exec -T postgres sh -lc 'exec psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' < migrations/verify_fresh_odds.sql
```

To train a separate V2 candidate manually later:

```bash
docker compose --profile v2-training run --rm trainer-v2
```

Use `existing_model_comparison.csv` to compare the preserved model on the same chronological validation fixtures. For a live inference check on a saved candidate, set `SEASON_ID` and `MATCHDAY` to the upcoming fixture group and run the following.

```bash
docker compose --profile v2-training run --rm trainer-v2 python -m src.predict_btts_v2 \
  --season "$SEASON_ID" --matchday "$MATCHDAY" --bundle /app/training-output/v2-latest-candidate
```

## Rollback

Stop the fresh writer first, preserve the V2 tables, restore V1 table names, then restore the pre-deployment code:

```bash
cd /opt/bp
docker compose stop collector
docker compose exec -T postgres sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' < migrations/001_fresh_odds_down.sql
git switch --detach "$(cat /opt/bp/backups/pre-iteration2-commit)"
docker compose up -d --build collector
```

The V2 rows remain in `rollback_v2_*`. Restore the legacy jobs to their recorded pre-cutover state. If migration rollback fails, keep collection stopped and inspect a restored copy of the dump before changing the production database.
