from __future__ import annotations

import argparse
import logging
import os
import sys

from src.config import load_settings
from src import db
from src.scraper import collect, login_once


def configure_logging(log_path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect betPawa virtual league results.")
    parser.add_argument(
        "command",
        choices=("collect", "login", "export"),
        help="Collect results, save a local browser login, or export local SQLite data.",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep Chrome open at the end of collect so you can inspect what happened.",
    )
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.log_path)

    if args.command == "login":
        login_once(settings)
        return 0

    if args.command == "export" or os.getenv("COLLECTOR_BACKEND", "sqlite") == "sqlite":
        conn = db.connect(settings.database_path)
        try:
            if args.command == "collect":
                collect(settings, conn, keep_open=args.keep_open)
            db.export_csvs(conn, settings.export_dir)
        finally:
            conn.close()
        return 0

    if os.getenv("COLLECTOR_BACKEND") != "postgres" or not os.getenv("DATABASE_URL"):
        parser.error("PostgreSQL collection requires COLLECTOR_BACKEND=postgres and DATABASE_URL")
    from src.postgres_db import connect, release_collection_lock, try_acquire_collection_lock
    conn = connect(os.environ["DATABASE_URL"])
    lock_acquired = False
    try:
        lock_acquired = try_acquire_collection_lock(conn)
        if not lock_acquired:
            logging.info("Another collection run is already active. Skipping this trigger.")
            return 0

        result = collect(settings, conn, keep_open=args.keep_open)
        logging.info(
            "Done. seasons=%s skipped=%s match_changes=%s",
            result.seasons_seen,
            result.seasons_skipped,
            result.match_rows,
        )
    finally:
        if lock_acquired:
            release_collection_lock(conn)
        conn.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
