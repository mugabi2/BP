from __future__ import annotations

import logging
import os
import subprocess
import sys
import time


def positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer: {raw}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero: {value}")
    return value


def run_collection() -> int:
    completed = subprocess.run([sys.executable, "collect_fresh.py"], check=False)
    return completed.returncode


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    interval_seconds = positive_int("FRESH_COLLECT_INTERVAL_SECONDS", 30)
    retry_seconds = positive_int("COLLECT_RETRY_SECONDS", 60)
    logging.info(
        "Fresh collector scheduler started. interval=%ss retry=%ss",
        interval_seconds,
        retry_seconds,
    )
    while True:
        started_at = time.monotonic()
        return_code = run_collection()
        elapsed = time.monotonic() - started_at
        delay = interval_seconds if return_code == 0 else retry_seconds
        logging.log(
            logging.INFO if return_code == 0 else logging.ERROR,
            "Collection exited with code %s after %ss; next attempt in %ss.",
            return_code,
            int(elapsed),
            delay,
        )
        time.sleep(delay)


if __name__ == "__main__":
    raise SystemExit(main())
