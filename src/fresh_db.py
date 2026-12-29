from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

import psycopg
from psycopg.rows import dict_row


FRESH_COLLECTION_LOCK_ID = 7794002
REQUIRED_TABLES = {
    "seasons",
    "fixtures",
    "odds_snapshots",
    "match_results",
    "collection_runs",
}
ODDS_FIELDS = (
    "odds_1",
    "odds_x",
    "odds_2",
    "odds_btts_yes",
    "odds_btts_no",
    "odds_over_1_5",
    "odds_under_1_5",
    "odds_over_2_5",
    "odds_under_2_5",
    "odds_over_3_5",
    "odds_under_3_5",
)


def normalize_team(value: str) -> str:
    normalized = " ".join(str(value).upper().split())
    if not normalized:
        raise ValueError("Team identity cannot be empty.")
    return normalized


def fixture_id_for(
    season_id: str,
    matchday: int,
    home_team: str,
    away_team: str,
    *,
    league_id: str = "7794",
) -> str:
    season = str(season_id).strip()
    home = normalize_team(home_team)
    away = normalize_team(away_team)
    day = int(matchday)
    if not season:
        raise ValueError("season_id is required for a fixture identity.")
    if day < 1:
        raise ValueError("matchday must be positive.")
    if home == away:
        raise ValueError("A fixture cannot contain the same home and away team.")
    canonical = f"betpawa|{str(league_id).strip()}|{season}|{day}|{home}|{away}"
    return "bp_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _canonical_odd(value: Any) -> str | None:
    if value is None or value == "":
        return None
    try:
        decimal = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal odd: {value!r}") from exc
    if not decimal.is_finite() or decimal < 1:
        raise ValueError(f"Decimal odd must be finite and at least 1: {value!r}")
    return format(decimal.quantize(Decimal("0.0001")), "f")


def normalize_odds(values: dict[str, Any]) -> dict[str, str | None]:
    return {field: _canonical_odd(values.get(field)) for field in ODDS_FIELDS}


def odds_fingerprint(values: dict[str, Any]) -> str:
    payload = normalize_odds(values)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def classify_capture_phase(start_label: str | None) -> str:
    label = " ".join(str(start_label or "").lower().split())
    countdown = re.fullmatch(r"starts in:\s*(\d+(?::\d{2}){0,2})", label)
    if countdown and any(int(part) for part in countdown[1].split(":")):
        return "pre_match"
    if any(token in label for token in ("live", "in play", "in-play")):
        return "in_play"
    if any(token in label for token in ("finished", "full time", "full-time")):
        return "post_match"
    return "unknown"


def connect(database_url: str):
    conn = psycopg.connect(database_url, row_factory=dict_row)
    verify_schema(conn)
    return conn


def verify_schema(conn) -> None:
    rows = conn.execute(
        """
        SELECT tablename
        FROM pg_tables
        WHERE schemaname = current_schema()
          AND tablename = ANY(%s)
        """,
        (list(REQUIRED_TABLES),),
    ).fetchall()
    present = {row["tablename"] for row in rows}
    missing = sorted(REQUIRED_TABLES - present)
    if missing:
        raise RuntimeError(
            "Fresh collection schema is not installed; missing tables: "
            + ", ".join(missing)
            + ". Apply migrations/001_fresh_odds_up.sql before starting this collector."
        )


def try_acquire_collection_lock(conn) -> bool:
    row = conn.execute(
        "SELECT pg_try_advisory_lock(%s) AS acquired",
        (FRESH_COLLECTION_LOCK_ID,),
    ).fetchone()
    return bool(row and row["acquired"])


def release_collection_lock(conn) -> None:
    conn.execute("SELECT pg_advisory_unlock(%s)", (FRESH_COLLECTION_LOCK_ID,))
    conn.commit()


def start_collection_run(conn, started_at: str) -> int:
    row = conn.execute(
        """
        INSERT INTO collection_runs (started_at)
        VALUES (%s)
        RETURNING collection_run_id
        """,
        (started_at,),
    ).fetchone()
    conn.commit()
    return int(row["collection_run_id"])


def finish_collection_run(
    conn,
    collection_run_id: int,
    *,
    finished_at: str,
    successful: bool,
    fixtures_seen: int,
    snapshots_inserted: int,
    results_inserted: int,
    error: str | None = None,
) -> None:
    conn.execute(
        """
        UPDATE collection_runs
        SET finished_at = %s,
            successful = %s,
            fixtures_seen = %s,
            snapshots_inserted = %s,
            results_inserted = %s,
            error = %s
        WHERE collection_run_id = %s
        """,
        (
            finished_at,
            successful,
            fixtures_seen,
            snapshots_inserted,
            results_inserted,
            error,
            collection_run_id,
        ),
    )
    conn.commit()


def upsert_season(conn, row: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO seasons (
            season_id, league_id, league_name, first_seen_at, last_seen_at
        ) VALUES (%(season_id)s, %(league_id)s, %(league_name)s,
                  %(captured_at)s, %(captured_at)s)
        ON CONFLICT (season_id) DO UPDATE SET
            league_id = excluded.league_id,
            league_name = excluded.league_name,
            last_seen_at = GREATEST(seasons.last_seen_at, excluded.last_seen_at)
        """,
        row,
    )


def upsert_fixture(conn, row: dict[str, Any]) -> str:
    fixture_id = fixture_id_for(
        row["season_id"],
        row["matchday"],
        row["home_team"],
        row["away_team"],
        league_id=row["league_id"],
    )
    payload = {
        **row,
        "fixture_id": fixture_id,
        "home_team": normalize_team(row["home_team"]),
        "away_team": normalize_team(row["away_team"]),
    }
    conn.execute(
        """
        INSERT INTO fixtures (
            fixture_id, season_id, league_id, matchday, home_team, away_team,
            source_url, start_label, kickoff_at, status, first_seen_at, last_seen_at
        ) VALUES (
            %(fixture_id)s, %(season_id)s, %(league_id)s, %(matchday)s,
            %(home_team)s, %(away_team)s, %(source_url)s, %(start_label)s,
            %(kickoff_at)s, %(status)s, %(captured_at)s, %(captured_at)s
        )
        ON CONFLICT (fixture_id) DO UPDATE SET
            source_url = excluded.source_url,
            start_label = excluded.start_label,
            kickoff_at = COALESCE(fixtures.kickoff_at, excluded.kickoff_at),
            status = CASE
                WHEN fixtures.status = 'finished' THEN fixtures.status
                ELSE excluded.status
            END,
            last_seen_at = GREATEST(fixtures.last_seen_at, excluded.last_seen_at),
            updated_at = now()
        """,
        payload,
    )
    return fixture_id


def insert_snapshot_if_changed(
    conn,
    *,
    fixture_id: str,
    captured_at: str,
    capture_phase: str,
    source_url: str,
    odds: dict[str, Any],
) -> bool:
    if capture_phase not in {"pre_match", "in_play", "post_match", "unknown"}:
        raise ValueError(f"Invalid capture phase: {capture_phase}")
    normalized = normalize_odds(odds)
    if not any(value is not None for value in normalized.values()):
        raise ValueError("At least one supported odd is required.")
    fingerprint = odds_fingerprint(normalized)
    latest = conn.execute(
        """
        SELECT odds_hash, capture_phase
        FROM odds_snapshots
        WHERE fixture_id = %s
        ORDER BY captured_at DESC, odds_snapshot_id DESC
        LIMIT 1
        """,
        (fixture_id,),
    ).fetchone()
    if latest and latest["odds_hash"] == fingerprint and latest["capture_phase"] == capture_phase:
        return False

    payload = {
        **normalized,
        "fixture_id": fixture_id,
        "captured_at": captured_at,
        "capture_phase": capture_phase,
        "odds_hash": fingerprint,
        "source_url": source_url,
    }
    row = conn.execute(
        """
        INSERT INTO odds_snapshots (
            fixture_id, captured_at, capture_phase, odds_hash,
            odds_1, odds_x, odds_2, odds_btts_yes, odds_btts_no,
            odds_over_1_5, odds_under_1_5,
            odds_over_2_5, odds_under_2_5,
            odds_over_3_5, odds_under_3_5,
            source_url
        ) VALUES (
            %(fixture_id)s, %(captured_at)s, %(capture_phase)s, %(odds_hash)s,
            %(odds_1)s, %(odds_x)s, %(odds_2)s,
            %(odds_btts_yes)s, %(odds_btts_no)s,
            %(odds_over_1_5)s, %(odds_under_1_5)s,
            %(odds_over_2_5)s, %(odds_under_2_5)s,
            %(odds_over_3_5)s, %(odds_under_3_5)s,
            %(source_url)s
        )
        ON CONFLICT (fixture_id, captured_at, odds_hash) DO NOTHING
        RETURNING odds_snapshot_id
        """,
        payload,
    ).fetchone()
    return row is not None


def pending_fixture_groups(conn, season_id: str, matchday: int, matchdays_per_season: int):
    return list(
        conn.execute(
            """
            SELECT season_id, matchday
            FROM fixtures
            WHERE status IN ('upcoming', 'live', 'unknown')
              AND (
                (season_id = %s AND matchday <= %s - 2)
                OR (season_id::numeric < %s::numeric AND (%s > 1 OR matchday < %s))
              )
            GROUP BY season_id, matchday
            ORDER BY min(result_checked_at) NULLS FIRST, min(first_seen_at)
            LIMIT 1
            """,
            (season_id, matchday, season_id, matchday, matchdays_per_season),
        ).fetchall()
    )


def mark_result_check(conn, season_id: str, matchday: int) -> None:
    conn.execute(
        """
        UPDATE fixtures SET result_checked_at = now()
        WHERE season_id = %s AND matchday = %s
        """,
        (str(season_id), int(matchday)),
    )
    conn.commit()


def upsert_match_results(
    conn,
    rows: Iterable[dict[str, Any]],
    *,
    league_id: str,
) -> int:
    changed = 0
    for raw in rows:
        fixture_id = fixture_id_for(
            raw["season_id"],
            raw["matchday"],
            raw["home_team"],
            raw["away_team"],
            league_id=league_id,
        )
        exists = conn.execute(
            "SELECT 1 FROM fixtures WHERE fixture_id = %s",
            (fixture_id,),
        ).fetchone()
        if not exists:
            continue
        payload = {
            **raw,
            "fixture_id": fixture_id,
            "home_team": normalize_team(raw["home_team"]),
            "away_team": normalize_team(raw["away_team"]),
        }
        result = conn.execute(
            """
            INSERT INTO match_results (
                fixture_id, season_id, matchday, home_team, away_team,
                halftime_home_goals, halftime_away_goals,
                fulltime_home_goals, fulltime_away_goals,
                finished_at, captured_at
            ) VALUES (
                %(fixture_id)s, %(season_id)s, %(matchday)s,
                %(home_team)s, %(away_team)s,
                %(halftime_home_goals)s, %(halftime_away_goals)s,
                %(fulltime_home_goals)s, %(fulltime_away_goals)s,
                %(finished_at)s, %(captured_at)s
            )
            ON CONFLICT (fixture_id) DO UPDATE SET
                halftime_home_goals = excluded.halftime_home_goals,
                halftime_away_goals = excluded.halftime_away_goals,
                fulltime_home_goals = excluded.fulltime_home_goals,
                fulltime_away_goals = excluded.fulltime_away_goals,
                finished_at = COALESCE(match_results.finished_at, excluded.finished_at),
                captured_at = LEAST(match_results.captured_at, excluded.captured_at),
                updated_at = now()
            RETURNING (xmax = 0) AS inserted
            """,
            payload,
        ).fetchone()
        conn.execute(
            """
            UPDATE fixtures
            SET status = 'finished', updated_at = now(), last_seen_at = GREATEST(last_seen_at, %s)
            WHERE fixture_id = %s
            """,
            (raw["captured_at"], fixture_id),
        )
        if result:
            changed += 1
    return changed
