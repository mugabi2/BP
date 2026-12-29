from __future__ import annotations

import argparse
import logging
import os
import sys

from src.config import load_settings
from src.fresh_collector import collect_fresh_once
from src.fresh_db import (
    connect,
    release_collection_lock,
    try_acquire_collection_lock,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect fixture-linked fresh odds and completed results."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scrape and validate fixture metadata without writing to PostgreSQL.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    settings = load_settings()

    if args.dry_run:
        result = collect_fresh_once(settings, dry_run=True)
        logging.info(
            "Dry run: season=%s matchday=%s fixtures=%s core_prices_complete=%s phase=%s markets=%s",
            result.season_id,
            result.matchday,
            result.fixtures_seen,
            result.complete_core_prices,
            result.capture_phase,
            ",".join(result.markets_seen),
        )
        return 0

    database_url = os.getenv("DATABASE_URL")
    if not database_url and not all(os.getenv(key) for key in ("PGHOST", "PGUSER", "PGDATABASE")):
        parser.error("Set DATABASE_URL or PGHOST, PGUSER and PGDATABASE, or use --dry-run.")
    conn = connect(database_url or "")
    acquired = False
    try:
        acquired = try_acquire_collection_lock(conn)
        if not acquired:
            logging.info("Another fresh collection run is active; skipping this trigger.")
            return 0
        result = collect_fresh_once(settings, conn)
        logging.info(
            "Fresh collection complete: season=%s matchday=%s fixtures=%s snapshots=%s results=%s",
            result.season_id,
            result.matchday,
            result.fixtures_seen,
            result.snapshots_inserted,
            result.results_inserted,
        )
        return 0
    finally:
        if acquired:
            release_collection_lock(conn)
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
