from __future__ import annotations

from typing import Any


ODDS_COLUMN_MAP = {
    "odd_1": "odds_1",
    "odd_x": "odds_x",
    "odd_2": "odds_2",
    "btts_yes": "odds_btts_yes",
    "btts_no": "odds_btts_no",
    "ou_over_1_5": "odds_over_1_5",
    "ou_under_1_5": "odds_under_1_5",
    "ou_over_2_5": "odds_over_2_5",
    "ou_under_2_5": "odds_under_2_5",
    "ou_over_3_5": "odds_over_3_5",
    "ou_under_3_5": "odds_under_3_5",
}


def odds_from_wide_row(row: dict[str, Any]) -> dict[str, Any]:
    return {target: row.get(source) for source, target in ODDS_COLUMN_MAP.items()}
