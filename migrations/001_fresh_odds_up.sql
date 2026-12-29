\set ON_ERROR_STOP on

BEGIN;

SELECT pg_advisory_xact_lock(7794002);
SET LOCAL search_path = public, pg_catalog;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    description TEXT NOT NULL
);

DO $archive$
DECLARE
    table_name TEXT;
    archived_name TEXT;
BEGIN
    IF EXISTS (SELECT 1 FROM schema_migrations WHERE version = '001') THEN
        RAISE EXCEPTION 'Fresh odds migration 001 is already applied';
    END IF;
    FOREACH table_name IN ARRAY ARRAY['fixtures', 'odds_snapshots', 'collection_runs', 'v2_training_dataset']
    LOOP
        IF to_regclass('public.' || table_name) IS NOT NULL THEN
            RAISE EXCEPTION 'Unexpected relation public.%. Review the production inventory before migration', table_name;
        END IF;
    END LOOP;
    FOREACH table_name IN ARRAY ARRAY['seasons', 'match_results']
    LOOP
        archived_name := 'v1_' || table_name;
        IF to_regclass('public.' || table_name) IS NULL THEN
            RAISE EXCEPTION 'Legacy relation public.% is missing. Review the production inventory', table_name;
        END IF;
        IF to_regclass('public.' || archived_name) IS NOT NULL THEN
            RAISE EXCEPTION 'Cannot archive public.%: public.% already exists', table_name, archived_name;
        END IF;
        EXECUTE format('ALTER TABLE public.%I RENAME TO %I', table_name, archived_name);
    END LOOP;
END
$archive$;

CREATE TABLE seasons (
    season_id TEXT CONSTRAINT fresh_seasons_pkey PRIMARY KEY,
    league_id TEXT NOT NULL,
    league_name TEXT NOT NULL,
    first_seen_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (length(btrim(season_id)) > 0)
);

CREATE TABLE fixtures (
    fixture_id TEXT CONSTRAINT fresh_fixtures_pkey PRIMARY KEY,
    season_id TEXT NOT NULL,
    league_id TEXT NOT NULL,
    matchday INTEGER NOT NULL CHECK (matchday > 0),
    home_team TEXT NOT NULL CHECK (length(btrim(home_team)) > 0),
    away_team TEXT NOT NULL CHECK (length(btrim(away_team)) > 0),
    source_url TEXT NOT NULL,
    start_label TEXT,
    kickoff_at TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'upcoming'
        CHECK (status IN ('upcoming', 'live', 'finished', 'cancelled', 'unknown')),
    first_seen_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    result_checked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT fresh_fixtures_season_fk
        FOREIGN KEY (season_id) REFERENCES seasons(season_id),
    CONSTRAINT fresh_fixtures_identity_key
        UNIQUE (season_id, matchday, home_team, away_team),
    CONSTRAINT fresh_fixtures_id_identity_key
        UNIQUE (fixture_id, season_id, matchday, home_team, away_team),
    CHECK (home_team <> away_team)
);

CREATE INDEX fresh_fixtures_pending_idx
    ON fixtures (status, season_id, matchday)
    WHERE status <> 'finished';

CREATE SEQUENCE fresh_odds_snapshot_id_seq;

CREATE TABLE odds_snapshots (
    odds_snapshot_id BIGINT NOT NULL DEFAULT nextval('fresh_odds_snapshot_id_seq')
        CONSTRAINT fresh_odds_snapshots_pkey PRIMARY KEY,
    fixture_id TEXT NOT NULL,
    captured_at TIMESTAMPTZ NOT NULL,
    capture_phase TEXT NOT NULL
        CHECK (capture_phase IN ('pre_match', 'in_play', 'post_match', 'unknown')),
    is_pre_match BOOLEAN GENERATED ALWAYS AS (capture_phase = 'pre_match') STORED,
    odds_hash TEXT NOT NULL,
    odds_1 NUMERIC(10,4),
    odds_x NUMERIC(10,4),
    odds_2 NUMERIC(10,4),
    odds_btts_yes NUMERIC(10,4),
    odds_btts_no NUMERIC(10,4),
    odds_over_1_5 NUMERIC(10,4),
    odds_under_1_5 NUMERIC(10,4),
    odds_over_2_5 NUMERIC(10,4),
    odds_under_2_5 NUMERIC(10,4),
    odds_over_3_5 NUMERIC(10,4),
    odds_under_3_5 NUMERIC(10,4),
    source_url TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT fresh_odds_snapshots_fixture_fk
        FOREIGN KEY (fixture_id) REFERENCES fixtures(fixture_id) ON DELETE RESTRICT,
    CONSTRAINT fresh_odds_snapshots_capture_key
        UNIQUE (fixture_id, captured_at, odds_hash),
    CHECK (odds_1 IS NULL OR odds_1 >= 1),
    CHECK (odds_x IS NULL OR odds_x >= 1),
    CHECK (odds_2 IS NULL OR odds_2 >= 1),
    CHECK (odds_btts_yes IS NULL OR odds_btts_yes >= 1),
    CHECK (odds_btts_no IS NULL OR odds_btts_no >= 1),
    CHECK (odds_over_1_5 IS NULL OR odds_over_1_5 >= 1),
    CHECK (odds_under_1_5 IS NULL OR odds_under_1_5 >= 1),
    CHECK (odds_over_2_5 IS NULL OR odds_over_2_5 >= 1),
    CHECK (odds_under_2_5 IS NULL OR odds_under_2_5 >= 1),
    CHECK (odds_over_3_5 IS NULL OR odds_over_3_5 >= 1),
    CHECK (odds_under_3_5 IS NULL OR odds_under_3_5 >= 1)
);

ALTER SEQUENCE fresh_odds_snapshot_id_seq OWNED BY odds_snapshots.odds_snapshot_id;

CREATE INDEX fresh_odds_snapshots_fixture_captured_idx
    ON odds_snapshots (fixture_id, captured_at DESC);
CREATE INDEX fresh_odds_snapshots_training_idx
    ON odds_snapshots (fixture_id, captured_at DESC)
    WHERE capture_phase = 'pre_match';

CREATE TABLE match_results (
    fixture_id TEXT CONSTRAINT fresh_match_results_pkey PRIMARY KEY,
    season_id TEXT NOT NULL,
    matchday INTEGER NOT NULL CHECK (matchday > 0),
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    halftime_home_goals INTEGER CHECK (halftime_home_goals >= 0),
    halftime_away_goals INTEGER CHECK (halftime_away_goals >= 0),
    fulltime_home_goals INTEGER NOT NULL CHECK (fulltime_home_goals >= 0),
    fulltime_away_goals INTEGER NOT NULL CHECK (fulltime_away_goals >= 0),
    target_btts INTEGER GENERATED ALWAYS AS (
        CASE WHEN fulltime_home_goals > 0 AND fulltime_away_goals > 0 THEN 1 ELSE 0 END
    ) STORED,
    finished_at TIMESTAMPTZ,
    captured_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT fresh_match_results_identity_key
        UNIQUE (season_id, matchday, home_team, away_team),
    CONSTRAINT fresh_match_results_fixture_identity_fk
        FOREIGN KEY (fixture_id, season_id, matchday, home_team, away_team)
        REFERENCES fixtures (fixture_id, season_id, matchday, home_team, away_team)
        ON DELETE RESTRICT
);

CREATE SEQUENCE fresh_collection_run_id_seq;

CREATE TABLE collection_runs (
    collection_run_id BIGINT NOT NULL DEFAULT nextval('fresh_collection_run_id_seq')
        CONSTRAINT fresh_collection_runs_pkey PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    successful BOOLEAN,
    fixtures_seen INTEGER NOT NULL DEFAULT 0,
    snapshots_inserted INTEGER NOT NULL DEFAULT 0,
    results_inserted INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER SEQUENCE fresh_collection_run_id_seq OWNED BY collection_runs.collection_run_id;

CREATE VIEW v2_training_dataset AS
SELECT
    f.fixture_id,
    f.season_id,
    f.matchday,
    f.home_team,
    f.away_team,
    r.halftime_home_goals,
    r.halftime_away_goals,
    r.fulltime_home_goals,
    r.fulltime_away_goals,
    r.target_btts,
    r.captured_at AS result_captured_at,
    o.captured_at AS odds_captured_at,
    o.odds_1,
    o.odds_x,
    o.odds_2,
    o.odds_btts_yes,
    o.odds_btts_no,
    o.odds_over_1_5,
    o.odds_under_1_5,
    o.odds_over_2_5,
    o.odds_under_2_5,
    o.odds_over_3_5,
    o.odds_under_3_5
FROM fixtures f
JOIN match_results r ON r.fixture_id = f.fixture_id
JOIN LATERAL (
    SELECT snapshot.*
    FROM odds_snapshots snapshot
    WHERE snapshot.fixture_id = f.fixture_id
      AND snapshot.capture_phase = 'pre_match'
      AND (f.kickoff_at IS NULL OR snapshot.captured_at < f.kickoff_at)
      AND snapshot.captured_at < r.captured_at
      AND snapshot.odds_1 IS NOT NULL AND snapshot.odds_x IS NOT NULL AND snapshot.odds_2 IS NOT NULL
      AND snapshot.odds_btts_yes IS NOT NULL AND snapshot.odds_btts_no IS NOT NULL
    ORDER BY snapshot.captured_at DESC, snapshot.odds_snapshot_id DESC
    LIMIT 1
) o ON TRUE;

INSERT INTO schema_migrations (version, description)
VALUES ('001', 'Archive V1 collection tables and create fixture-linked fresh odds schema');

COMMIT;
