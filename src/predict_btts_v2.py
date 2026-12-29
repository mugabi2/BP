from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from joblib import load

from .btts_training import ROOT, TRACKING_COLUMNS
from .fresh_features import build_fresh_feature_table, model_inputs
from .fresh_training_data import load_fresh_live_frames


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Score upcoming fixtures with a separate V2 candidate bundle.")
    parser.add_argument("--season", required=True)
    parser.add_argument("--matchday", required=True, type=int)
    parser.add_argument("--bundle", required=True, type=Path)
    args = parser.parse_args()

    history, fixtures = load_fresh_live_frames(
        args.season, args.matchday, os.getenv("TRAINING_DATABASE_URL") or os.getenv("DATABASE_URL")
    )
    table = build_fresh_feature_table(history, fixtures)
    metadata = json.loads((args.bundle / "btts_feature_columns.json").read_text(encoding="utf-8"))
    model = load(args.bundle / "btts_model.joblib")
    predictions = table[TRACKING_COLUMNS].copy()
    predictions["btts_yes_probability"] = model.predict_proba(model_inputs(table, metadata["feature_columns"]))[:, 1]
    print(predictions.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
