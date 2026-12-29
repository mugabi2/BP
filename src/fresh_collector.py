from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from playwright.sync_api import sync_playwright

from .config import Settings
from .fresh_db import (
    classify_capture_phase,
    finish_collection_run,
    insert_snapshot_if_changed,
    mark_result_check,
    pending_fixture_groups,
    start_collection_run,
    upsert_fixture,
    upsert_match_results,
    upsert_season,
)
from .fresh_logic import odds_from_wide_row
from .odds_scraper import (
    extract_visible_odds,
    open_upcoming_page,
    pivot_odds_rows,
    read_page_metadata,
    select_market,
)
from .scraper import (
    _main_results_text,
    extract_match_rows_from_text,
    matchday_url,
    now_iso,
    wait_for_matchday_content,
)


FRESH_MARKETS = ("1X2", "O/U", "BTTS")


@dataclass(frozen=True)
class FreshCollectionResult:
    season_id: str
    matchday: int
    fixtures_seen: int
    snapshots_inserted: int
    results_inserted: int
    markets_seen: tuple[str, ...]
    complete_core_prices: int
    capture_phase: str


def _open_browser(settings: Settings):
    playwright = sync_playwright().start()
    browser = playwright.chromium.launch(
        headless=settings.headless,
        args=["--disable-quic"],
    )
    context = browser.new_context(viewport={"width": 1366, "height": 900})
    page = context.new_page()
    return playwright, context, page


def _capture_upcoming(page, settings: Settings):
    open_upcoming_page(page, settings)
    metadata = read_page_metadata(page, settings)
    if not metadata.get("season_id"):
        raise RuntimeError("Upcoming page did not expose a season ID; refusing to guess fixture identity.")
    if not metadata.get("matchday"):
        raise RuntimeError("Upcoming page did not expose a matchday; refusing to guess fixture identity.")

    raw_rows: list[dict[str, Any]] = []
    markets_seen: list[str] = []
    phase = classify_capture_phase(metadata.get("start_label"))
    for market in FRESH_MARKETS:
        if not select_market(page, market, settings.action_delay_ms) and market != "1X2":
            continue
        rows = extract_visible_odds(page, settings, "", metadata, market, include_unpriced=True)
        observed = read_page_metadata(page, settings)
        identity_fields = ("season_id", "matchday", "source_url")
        if any(observed[field] != metadata[field] for field in identity_fields):
            raise RuntimeError("Upcoming fixture identity changed during odds capture. Retry on the next poll.")
        if classify_capture_phase(observed.get("start_label")) != phase:
            raise RuntimeError("Upcoming capture phase changed during odds capture. Retry on the next poll.")
        if any(row["column"] for row in rows):
            markets_seen.append(market)
        raw_rows.extend(rows)

    fixtures = pivot_odds_rows(raw_rows)
    if not fixtures:
        raise RuntimeError("No upcoming fixtures were parsed.")
    captured_at = now_iso()
    kickoff_at = None
    if phase == "pre_match":
        countdown = observed["start_label"].split(":", 1)[1].strip()
        remaining = sum(int(part) * 60**position for position, part in enumerate(reversed(countdown.split(":"))))
        kickoff_at = datetime.fromisoformat(captured_at) + timedelta(seconds=remaining - 1)
    return metadata, fixtures, tuple(markets_seen), captured_at, phase, kickoff_at


def _capture_completed_results(
    page,
    conn,
    settings: Settings,
    *,
    current_season_id: str,
    current_matchday: int,
) -> int:
    changed = 0
    groups = pending_fixture_groups(conn, current_season_id, current_matchday, settings.matchdays_per_season)
    for group in groups:
        season_id = str(group["season_id"])
        matchday = int(group["matchday"])
        mark_result_check(conn, season_id, matchday)
        expected_url = matchday_url(settings, season_id, matchday)
        page.goto(
            expected_url,
            wait_until="load",
            timeout=60_000,
        )
        page.wait_for_timeout(settings.action_delay_ms)
        wait_for_matchday_content(page, matchday, settings.page_ready_timeout_ms)
        result_text = _main_results_text(page)
        if page.url != expected_url or not re.search(rf"\bMatchday\s*:?\s*0*{matchday}\b", result_text, re.I):
            logging.warning("Unable to verify result page for season %s matchday %s", season_id, matchday)
            continue
        result_capture = now_iso()
        rows = extract_match_rows_from_text(result_text, season_id, matchday, result_capture)
        prepared = [
            {**row, "finished_at": None}
            for row in rows
        ]
        changed += upsert_match_results(conn, prepared, league_id=settings.league_id)
        conn.commit()
    return changed


def collect_fresh_once(
    settings: Settings,
    conn=None,
    *,
    dry_run: bool = False,
) -> FreshCollectionResult:
    if not dry_run and conn is None:
        raise ValueError("A PostgreSQL connection is required unless dry_run=True.")

    run_id = start_collection_run(conn, now_iso()) if conn is not None else None
    fixtures_seen = snapshots_inserted = results_inserted = 0
    playwright = context = None
    try:
        playwright, context, page = _open_browser(settings)
        metadata, fixture_rows, markets_seen, captured_at, phase, kickoff_at = _capture_upcoming(page, settings)
        season_id = str(metadata["season_id"])
        matchday = int(metadata["matchday"])
        fixtures_seen = len(fixture_rows)
        core_prices = ("odd_1", "odd_x", "odd_2", "btts_yes", "btts_no")
        complete_core_prices = sum(all(row.get(price) for price in core_prices) for row in fixture_rows)

        if conn is not None:
            upsert_season(
                conn,
                {
                    "season_id": season_id,
                    "league_id": settings.league_id,
                    "league_name": settings.league_name,
                    "captured_at": captured_at,
                },
            )
            for row in fixture_rows:
                fixture_id = upsert_fixture(
                    conn,
                    {
                        "season_id": season_id,
                        "league_id": settings.league_id,
                        "matchday": matchday,
                        "home_team": row["home_team"],
                        "away_team": row["away_team"],
                        "source_url": row["source_url"],
                        "start_label": row.get("start_label"),
                        "kickoff_at": kickoff_at,
                        "status": {"pre_match": "upcoming", "in_play": "live"}.get(phase, "unknown"),
                        "captured_at": captured_at,
                    },
                )
                odds = odds_from_wide_row(row)
                if any(odds.values()) and insert_snapshot_if_changed(
                    conn,
                    fixture_id=fixture_id,
                    captured_at=captured_at,
                    capture_phase=phase,
                    source_url=row["source_url"],
                    odds=odds,
                ):
                    snapshots_inserted += 1
            conn.commit()
            results_inserted = _capture_completed_results(
                page,
                conn,
                settings,
                current_season_id=season_id,
                current_matchday=matchday,
            )

        result = FreshCollectionResult(
            season_id=season_id,
            matchday=matchday,
            fixtures_seen=fixtures_seen,
            snapshots_inserted=snapshots_inserted,
            results_inserted=results_inserted,
            markets_seen=markets_seen,
            complete_core_prices=complete_core_prices,
            capture_phase=phase,
        )
        if run_id is not None:
            finish_collection_run(
                conn,
                run_id,
                finished_at=now_iso(),
                successful=True,
                fixtures_seen=fixtures_seen,
                snapshots_inserted=snapshots_inserted,
                results_inserted=results_inserted,
            )
        return result
    except Exception as exc:
        if conn is not None:
            conn.rollback()
        if run_id is not None:
            finish_collection_run(
                conn,
                run_id,
                finished_at=now_iso(),
                successful=False,
                fixtures_seen=fixtures_seen,
                snapshots_inserted=snapshots_inserted,
                results_inserted=results_inserted,
                error=f"{type(exc).__name__}: {exc}",
            )
        raise
    finally:
        if context is not None:
            context.close()
        if playwright is not None:
            playwright.stop()
