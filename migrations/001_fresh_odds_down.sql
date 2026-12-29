\set ON_ERROR_STOP on

BEGIN;

SELECT pg_advisory_xact_lock(7794002);
SET LOCAL search_path = public, pg_catalog;

DO $guard$
DECLARE
    table_name TEXT;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM schema_migrations WHERE version = '001') THEN
        RAISE EXCEPTION 'Fresh odds migration 001 is not applied';
    END IF;
    FOREACH table_name IN ARRAY ARRAY[
        'rollback_v2_seasons',
        'rollback_v2_fixtures',
        'rollback_v2_odds_snapshots',
        'rollback_v2_match_results',
        'rollback_v2_collection_runs'
    ]
    LOOP
        IF to_regclass('public.' || table_name) IS NOT NULL THEN
            RAISE EXCEPTION 'Rollback preservation table public.% already exists', table_name;
        END IF;
    END LOOP;
END
$guard$;

DROP VIEW IF EXISTS v2_training_dataset;

ALTER TABLE IF EXISTS collection_runs RENAME TO rollback_v2_collection_runs;
ALTER TABLE IF EXISTS match_results RENAME TO rollback_v2_match_results;
ALTER TABLE IF EXISTS odds_snapshots RENAME TO rollback_v2_odds_snapshots;
ALTER TABLE IF EXISTS fixtures RENAME TO rollback_v2_fixtures;
ALTER TABLE IF EXISTS seasons RENAME TO rollback_v2_seasons;

DO $restore$
DECLARE
    table_name TEXT;
    archived_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY['seasons', 'match_results']
    LOOP
        archived_name := 'v1_' || table_name;
        IF to_regclass('public.' || archived_name) IS NOT NULL THEN
            IF to_regclass('public.' || table_name) IS NOT NULL THEN
                RAISE EXCEPTION 'Cannot restore public.% because it already exists', table_name;
            END IF;
            EXECUTE format('ALTER TABLE public.%I RENAME TO %I', archived_name, table_name);
        END IF;
    END LOOP;
END
$restore$;

DELETE FROM schema_migrations WHERE version = '001';

COMMIT;
