from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .btts_training import (
    LIVE_GAP_MATCHDAYS,
    add_implied_odds_features,
    build_base_feature_record,
    make_stats_bundle,
    make_team_match_rows,
)
from .fresh_db import ODDS_FIELDS


def _performance(rows: pd.DataFrame, prefix: str) -> dict[str, Any]:
    return {
        f"{prefix}_matches": len(rows),
        f"{prefix}_scored_rate": rows["scored"].mean(),
        f"{prefix}_conceded_rate": rows["conceded"].mean(),
        f"{prefix}_avg_goals_for": rows["goals_for"].mean(),
        f"{prefix}_avg_goals_against": rows["goals_against"].mean(),
        f"{prefix}_points_per_match": rows["points"].mean(),
        f"{prefix}_btts_rate": rows["btts"].mean(),
    }


def _extended_features(current: pd.DataFrame, previous: pd.DataFrame, home: str, away: str):
    features = {}
    for side, team, opponent in (("home", home, away), ("away", away, home)):
        season_team = current[current["team"] == team]
        prior_team = previous[previous["team"] == team]
        features.update(_performance(season_team.tail(10), f"{side}_last_10"))
        features.update(_performance(season_team[season_team["side"] == side], f"{side}_venue"))
        features.update(_performance(prior_team, f"{side}_prior_seasons"))
        meetings = pd.concat([prior_team, season_team], ignore_index=True)
        features.update(_performance(meetings[meetings["opponent"] == opponent].tail(10), f"{side}_h2h"))
    return features


def build_fresh_feature_table(history: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Build the same as-of feature matrix for labeled and upcoming V2 fixtures."""
    if fixtures.empty:
        raise ValueError("No V2 fixtures with complete pre-match prices are available.")
    history = history.copy()
    history["season_order"] = pd.to_numeric(history["season_id"], errors="raise")
    history["available_at"] = pd.to_datetime(history["captured_at"], utc=True, errors="coerce", format="mixed")
    history = history.sort_values(["season_order", "matchday"])
    fixture_rows = add_implied_odds_features(fixtures)
    target_available = "target_btts" in fixture_rows
    records = []
    bundles = {}
    for _, fixture in fixture_rows.iterrows():
        season = str(fixture["season_id"])
        cutoff_day = int(fixture["matchday"]) - LIVE_GAP_MATCHDAYS
        as_of = pd.to_datetime(fixture["odds_captured_at"], utc=True)
        if pd.isna(as_of):
            raise ValueError("A valid odds capture time is required to build V2 features.")
        cache_key = (season, cutoff_day, as_of)
        if cache_key not in bundles:
            available = history[history["available_at"] <= as_of]
            current = available[(available["season_id"] == season) & (available["matchday"] <= cutoff_day)]
            prior = available[available["season_order"] < int(season)]
            bundles[cache_key] = (
                make_stats_bundle(current, season, cutoff_day),
                make_team_match_rows(current),
                make_team_match_rows(prior),
            )
        bundle, current_teams, prior_teams = bundles[cache_key]
        record = build_base_feature_record(fixture, bundle, include_target=target_available)
        record["matchday_number"] = int(fixture["matchday"])
        record.update(_extended_features(current_teams, prior_teams, fixture["home_team"], fixture["away_team"]))
        for column in (*ODDS_FIELDS, "implied_home_prob", "implied_draw_prob", "implied_away_prob",
                       "implied_btts_yes_prob", "implied_btts_no_prob", "btts_market_margin",
                       "market_btts_yes_prob_norm", "market_btts_no_prob_norm"):
            record[column] = pd.to_numeric(fixture.get(column, np.nan), errors="coerce")
        records.append(record)

    table = pd.DataFrame.from_records(records)
    identities = pd.get_dummies(table[["home_team", "away_team"]], prefix=["identity_home", "identity_away"], dtype=float)
    return pd.concat([table, identities], axis=1)


def model_inputs(table: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    missing = [name for name in feature_columns if name not in table and not name.startswith("identity_")]
    if missing:
        raise ValueError("Missing V2 model features: " + ", ".join(missing))
    return table.reindex(columns=feature_columns, fill_value=0)


def split_fresh_fixture_groups(table: pd.DataFrame, validation_fraction: float):
    ordered = table.assign(season_order=pd.to_numeric(table["season_id"], errors="raise"))
    group_columns = ["season_order", "target_matchday"]
    ordered = ordered.sort_values(group_columns + ["home_team", "away_team"])
    groups = ordered[group_columns].drop_duplicates()
    split_index = int(len(groups) * (1 - validation_fraction))
    if split_index < 1 or split_index >= len(groups):
        raise ValueError("Collect additional complete V2 matchdays before training.")
    holdout_groups = pd.MultiIndex.from_frame(groups.iloc[split_index:])
    is_holdout = pd.MultiIndex.from_frame(ordered[group_columns]).isin(holdout_groups)
    train = ordered.loc[~is_holdout].drop(columns="season_order")
    holdout = ordered.loc[is_holdout].drop(columns="season_order")
    if train["target_btts"].nunique() != 2 or holdout["target_btts"].nunique() != 2:
        raise ValueError("Collect additional V2 matchdays with both BTTS outcomes before training.")
    return train, holdout
