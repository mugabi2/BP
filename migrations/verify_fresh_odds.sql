\set ON_ERROR_STOP on

-- Inventory: review this before applying the migration.
SELECT schemaname, tablename
FROM pg_tables
WHERE schemaname = 'public'
ORDER BY tablename;

-- V1 preservation and active table counts.
SELECT 'v1_seasons' AS table_name, count(*) AS row_count FROM v1_seasons
UNION ALL
SELECT 'v1_match_results', count(*) FROM v1_match_results
UNION ALL
SELECT 'seasons', count(*) FROM seasons
UNION ALL
SELECT 'fixtures', count(*) FROM fixtures
UNION ALL
SELECT 'odds_snapshots', count(*) FROM odds_snapshots
UNION ALL
SELECT 'match_results', count(*) FROM match_results
ORDER BY table_name;

-- Duplicate fixture identities: expected zero rows.
SELECT season_id, matchday, home_team, away_team, count(*)
FROM fixtures
GROUP BY season_id, matchday, home_team, away_team
HAVING count(*) > 1;

-- Results that do not match their fixture identity: expected zero rows.
SELECT r.*
FROM match_results r
LEFT JOIN fixtures f
  ON f.fixture_id = r.fixture_id
 AND f.season_id = r.season_id
 AND f.matchday = r.matchday
 AND f.home_team = r.home_team
 AND f.away_team = r.away_team
WHERE f.fixture_id IS NULL;

-- Snapshot coverage and number of changed prices per fixture.
SELECT
    f.season_id,
    f.matchday,
    f.home_team,
    f.away_team,
    count(o.odds_snapshot_id) AS snapshots,
    min(o.captured_at) AS first_capture,
    max(o.captured_at) AS last_capture
FROM fixtures f
LEFT JOIN odds_snapshots o ON o.fixture_id = f.fixture_id
GROUP BY f.fixture_id
ORDER BY f.season_id, f.matchday, f.home_team;

-- Finished fixtures missing a result or valid pre-match odds.
SELECT
    f.fixture_id,
    f.season_id,
    f.matchday,
    f.home_team,
    f.away_team,
    (r.fixture_id IS NULL) AS missing_result,
    NOT EXISTS (
        SELECT 1 FROM odds_snapshots o
        WHERE o.fixture_id = f.fixture_id
          AND o.capture_phase = 'pre_match'
          AND (f.kickoff_at IS NULL OR o.captured_at < f.kickoff_at)
          AND (r.captured_at IS NULL OR o.captured_at < r.captured_at)
          AND o.odds_1 IS NOT NULL AND o.odds_x IS NOT NULL AND o.odds_2 IS NOT NULL
          AND o.odds_btts_yes IS NOT NULL AND o.odds_btts_no IS NOT NULL
    ) AS missing_pre_match_odds
FROM fixtures f
LEFT JOIN match_results r ON r.fixture_id = f.fixture_id
WHERE f.status = 'finished'
  AND (
      r.fixture_id IS NULL
      OR NOT EXISTS (
          SELECT 1 FROM odds_snapshots o
          WHERE o.fixture_id = f.fixture_id
            AND o.capture_phase = 'pre_match'
            AND (f.kickoff_at IS NULL OR o.captured_at < f.kickoff_at)
            AND (r.captured_at IS NULL OR o.captured_at < r.captured_at)
            AND o.odds_1 IS NOT NULL AND o.odds_x IS NOT NULL AND o.odds_2 IS NOT NULL
            AND o.odds_btts_yes IS NOT NULL AND o.odds_btts_no IS NOT NULL
      )
  )
ORDER BY f.season_id, f.matchday, f.home_team;

-- Leakage check: expected zero.
SELECT count(*) AS invalid_training_rows
FROM v2_training_dataset d
JOIN fixtures f ON f.fixture_id = d.fixture_id
WHERE d.odds_captured_at >= f.kickoff_at OR d.odds_captured_at >= d.result_captured_at;

-- Training completeness by season/matchday.
SELECT season_id, matchday, count(*) AS labeled_fixtures
FROM v2_training_dataset
GROUP BY season_id, matchday
ORDER BY season_id, matchday;
