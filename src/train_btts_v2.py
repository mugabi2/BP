from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from .btts_training import (
    LIVE_GAP_MATCHDAYS,
    PICK_THRESHOLD,
    TrainingConfig,
    run_training,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a separate BTTS candidate using only fixture-linked fresh pre-match odds."
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("TRAINING_DATABASE_URL") or os.getenv("DATABASE_URL"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            os.getenv(
                "V2_TRAINING_OUTPUT_DIR",
                str(ROOT / "training-output" / "v2-latest-candidate"),
            )
        ),
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    args = parse_args()
    result = run_training(
        TrainingConfig(
            data_source="postgres",
            database_url=args.database_url,
            output_dir=args.output_dir.resolve(),
            live_gap_matchdays=LIVE_GAP_MATCHDAYS,
            pick_threshold=PICK_THRESHOLD,
            use_database_lock=True,
            fresh_dataset=True,
        )
    )
    print(
        "Fresh-odds candidate complete: "
        f"selected={result.selected_model_name}, bundle={result.model_path.parent}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
