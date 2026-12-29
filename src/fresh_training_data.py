from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import psycopg
from psycopg.rows import dict_row

from .training_data import MATCH_RESULT_COLUMNS, normalize_results_dataframe


@dataclass(frozen=True)
class FreshTrainingFrames:
    history_results: pd.DataFrame
    target_results: pd.DataFrame


def _table_exists(conn, table_name: str) -> bool:
    row = conn.execute("SELECT to_regclass(%s) AS relation", (f"public.{table_name}",)).fetchone()
    return bool(row and row["relation"])


def _history_query(include_v1: bool) -> str:
    columns = """
        season_id, matchday, home_team, away_team,
        halftime_home_goals, halftime_away_goals,
        fulltime_home_goals, fulltime_away_goals, captured_at
    """
    active = f"SELECT {columns} FROM match_results"
    if not include_v1:
        return active
    archived = f"SELECT {columns} FROM v1_match_results"
    # Prefer active rows if a fixture exists on both sides of the cutover.
    return f"""
        SELECT {columns}
        FROM (
            SELECT 0 AS source_priority, active_rows.* FROM ({active}) active_rows
            UNION ALL
            SELECT 1 AS source_priority, archived_rows.* FROM ({archived}) archived_rows
        ) combined
        ORDER BY source_priority
    """


def load_fresh_training_frames(database_url: str | None = None) -> FreshTrainingFrames:
    with psycopg.connect(database_url or "", row_factory=dict_row) as conn:
        include_v1 = _table_exists(conn, "v1_match_results")
        history_rows = conn.execute(_history_query(include_v1)).fetchall()
        dataset_rows = conn.execute(
            """
            SELECT *
            FROM v2_training_dataset
            ORDER BY season_id, matchday, home_team, away_team
            """
        ).fetchall()

    history = normalize_results_dataframe(pd.DataFrame(history_rows, columns=MATCH_RESULT_COLUMNS))
    history.attrs["training_data_source"] = "postgres_fresh_odds_with_v1_history"

    dataset = pd.DataFrame(dataset_rows)
    if dataset.empty:
        raise ValueError(
            "The fresh training dataset has no completed fixtures with valid pre-match odds. "
            "Keep the existing model until enough labeled V2 rows have accumulated."
        )

    target_raw = dataset.rename(columns={"result_captured_at": "captured_at"})
    targets = normalize_results_dataframe(target_raw)
    targets.attrs["training_data_source"] = "postgres_fresh_odds_targets"

    return FreshTrainingFrames(history, targets)


def load_fresh_live_frames(season_id: str, matchday: int, database_url: str | None = None):
    with psycopg.connect(database_url or "", row_factory=dict_row) as conn:
        history_rows = conn.execute(_history_query(_table_exists(conn, "v1_match_results"))).fetchall()
        fixture_rows = conn.execute(
            """
            SELECT f.season_id, f.matchday, f.home_team, f.away_team, o.*
            FROM fixtures f
            JOIN LATERAL (
                SELECT s.*, s.captured_at AS odds_captured_at
                FROM odds_snapshots s
                WHERE s.fixture_id = f.fixture_id
                  AND s.capture_phase = 'pre_match'
                  AND (f.kickoff_at IS NULL OR s.captured_at < f.kickoff_at)
                  AND s.odds_1 IS NOT NULL AND s.odds_x IS NOT NULL AND s.odds_2 IS NOT NULL
                  AND s.odds_btts_yes IS NOT NULL AND s.odds_btts_no IS NOT NULL
                ORDER BY s.captured_at DESC, s.odds_snapshot_id DESC
                LIMIT 1
            ) o ON TRUE
            WHERE f.season_id = %s AND f.matchday = %s AND f.status = 'upcoming'
              AND (f.kickoff_at IS NULL OR f.kickoff_at > now())
              AND f.last_seen_at > now() - interval '90 seconds'
            ORDER BY f.home_team, f.away_team
            """,
            (season_id, matchday),
        ).fetchall()
    history = normalize_results_dataframe(pd.DataFrame(history_rows, columns=MATCH_RESULT_COLUMNS))
    return history, pd.DataFrame(fixture_rows)
