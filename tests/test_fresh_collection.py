from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd

from src.btts_training import (
    build_training_table,
    evaluate_saved_model_bundle,
    make_odds_template,
)
from src.fresh_db import (
    classify_capture_phase,
    fixture_id_for,
    insert_snapshot_if_changed,
    odds_fingerprint,
    upsert_match_results,
)
from src.fresh_logic import odds_from_wide_row
from src.fresh_features import build_fresh_feature_table, model_inputs
from src.training_data import normalize_results_dataframe


class _SnapshotConnection:
    def __init__(self, latest=None, inserted=True):
        self.latest = latest
        self.inserted = inserted
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        if "SELECT odds_hash" in sql:
            return _Result(self.latest)
        if "INSERT INTO odds_snapshots" in sql:
            return _Result({"odds_snapshot_id": 1} if self.inserted else None)
        raise AssertionError(sql)


class _ResultConnection:
    def __init__(self, known_fixture_id: str):
        self.known_fixture_id = known_fixture_id
        self.inserted = []

    def execute(self, sql, params=None):
        if "SELECT 1 FROM fixtures" in sql:
            return _Result({"exists": 1} if params[0] == self.known_fixture_id else None)
        if "INSERT INTO match_results" in sql:
            self.inserted.append(params)
            return _Result({"inserted": True})
        if "UPDATE fixtures" in sql:
            return _Result(None)
        raise AssertionError(sql)


class _Result:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


def _results() -> pd.DataFrame:
    rows = []
    for matchday in range(1, 5):
        rows.extend(
            [
                {
                    "season_id": "100",
                    "matchday": matchday,
                    "home_team": "AAA",
                    "away_team": "BBB",
                    "fulltime_home_goals": matchday % 3,
                    "fulltime_away_goals": 1,
                    "captured_at": "2026-01-01T00:00:00Z",
                },
                {
                    "season_id": "100",
                    "matchday": matchday,
                    "home_team": "CCC",
                    "away_team": "DDD",
                    "fulltime_home_goals": 0,
                    "fulltime_away_goals": matchday % 2,
                    "captured_at": "2026-01-01T00:00:00Z",
                },
            ]
        )
    return normalize_results_dataframe(pd.DataFrame(rows))


class FreshCollectionTests(unittest.TestCase):
    def test_fixture_identity_includes_season_matchday_and_direction(self) -> None:
        base = fixture_id_for("100", 3, "AAA", "BBB")
        self.assertEqual(base, fixture_id_for("100", 3, " aaa ", "bbb"))
        self.assertNotEqual(base, fixture_id_for("101", 3, "AAA", "BBB"))
        self.assertNotEqual(base, fixture_id_for("100", 4, "AAA", "BBB"))
        self.assertNotEqual(base, fixture_id_for("100", 3, "BBB", "AAA"))

    def test_odds_fingerprint_is_order_independent_and_change_sensitive(self) -> None:
        first = odds_fingerprint({"odds_1": "2.10", "odds_btts_yes": "1.70"})
        same = odds_fingerprint({"odds_btts_yes": 1.7, "odds_1": 2.1})
        changed = odds_fingerprint({"odds_1": "2.11", "odds_btts_yes": "1.70"})
        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)

    def test_unchanged_latest_snapshot_is_not_duplicated(self) -> None:
        odds = {"odds_1": "2.10", "odds_btts_yes": "1.70"}
        conn = _SnapshotConnection(
            latest={
                "odds_hash": odds_fingerprint(odds),
                "capture_phase": "pre_match",
            }
        )
        inserted = insert_snapshot_if_changed(
            conn,
            fixture_id="fixture",
            captured_at="2026-01-01T00:00:00Z",
            capture_phase="pre_match",
            source_url="https://example.test",
            odds=odds,
        )
        self.assertFalse(inserted)
        self.assertFalse(any("INSERT INTO odds_snapshots" in call[0] for call in conn.calls))

    def test_changed_snapshot_is_inserted(self) -> None:
        conn = _SnapshotConnection(
            latest={
                "odds_hash": odds_fingerprint({"odds_1": "2.00"}),
                "capture_phase": "pre_match",
            }
        )
        inserted = insert_snapshot_if_changed(
            conn,
            fixture_id="fixture",
            captured_at="2026-01-01T00:00:01Z",
            capture_phase="pre_match",
            source_url="https://example.test",
            odds={"odds_1": "2.10"},
        )
        self.assertTrue(inserted)

    def test_capture_phase_does_not_guess_clock_time(self) -> None:
        self.assertEqual(classify_capture_phase("Starts in: 00:42"), "pre_match")
        self.assertEqual(classify_capture_phase("Starts in: 00:00"), "unknown")
        self.assertEqual(classify_capture_phase("LIVE"), "in_play")
        self.assertEqual(classify_capture_phase("13:45 PM"), "unknown")

    def test_result_association_ignores_unknown_fixture(self) -> None:
        known_id = fixture_id_for("100", 2, "AAA", "BBB")
        conn = _ResultConnection(known_id)
        changed = upsert_match_results(
            conn,
            [
                {
                    "season_id": "100",
                    "matchday": 2,
                    "home_team": "AAA",
                    "away_team": "BBB",
                    "halftime_home_goals": 0,
                    "halftime_away_goals": 0,
                    "fulltime_home_goals": 1,
                    "fulltime_away_goals": 1,
                    "finished_at": "2026-01-01T00:00:00Z",
                    "captured_at": "2026-01-01T00:00:00Z",
                },
                {
                    "season_id": "100",
                    "matchday": 2,
                    "home_team": "CCC",
                    "away_team": "DDD",
                    "halftime_home_goals": 0,
                    "halftime_away_goals": 0,
                    "fulltime_home_goals": 0,
                    "fulltime_away_goals": 1,
                    "finished_at": "2026-01-01T00:00:00Z",
                    "captured_at": "2026-01-01T00:00:00Z",
                },
            ],
            league_id="7794",
        )
        self.assertEqual(changed, 1)
        self.assertEqual(len(conn.inserted), 1)

    def test_wide_row_maps_required_markets(self) -> None:
        mapped = odds_from_wide_row(
            {
                "odd_1": "2.0",
                "odd_x": "3.0",
                "odd_2": "4.0",
                "btts_yes": "1.8",
                "btts_no": "1.9",
                "ou_over_2_5": "2.1",
                "ou_under_2_5": "1.7",
            }
        )
        self.assertEqual(mapped["odds_btts_yes"], "1.8")
        self.assertEqual(mapped["odds_over_2_5"], "2.1")


class FreshTrainingTests(unittest.TestCase):
    def test_shared_live_features_use_only_available_n_minus_two_and_prior_results(self) -> None:
        current = _results()
        previous = current.assign(season_id="99")
        future = current.assign(season_id="101")
        late = current[(current["matchday"] == 1) & (current["home_team"] == "AAA")].assign(
            captured_at="2026-01-03T00:00:00Z"
        )
        current = current.drop(late.index)
        history = pd.concat([current, previous, future, late], ignore_index=True)
        fixture = pd.DataFrame([{
            "season_id": "100", "matchday": 4, "home_team": "AAA", "away_team": "BBB",
            "odds_captured_at": "2026-01-02T00:00:00Z", "odds_over_2_5": 2.1,
        }])
        live = build_fresh_feature_table(history, fixture)
        training = build_fresh_feature_table(history, fixture.assign(target_btts=1))
        pd.testing.assert_frame_equal(live, training.drop(columns="target_btts"))
        self.assertEqual(live.iloc[0]["feature_cutoff_matchday"], 2)
        self.assertEqual(live.iloc[0]["home_last_10_matches"], 1)
        self.assertEqual(live.iloc[0]["home_prior_seasons_matches"], 4)
        self.assertEqual(live.iloc[0]["home_h2h_matches"], 5)
        self.assertEqual(live.iloc[0]["odds_over_2_5"], 2.1)
        self.assertEqual(model_inputs(live, ["identity_home_ZZZ"]).iloc[0, 0], 0)

    def test_training_targets_are_limited_to_fresh_labeled_rows(self) -> None:
        history = _results()
        targets = history[
            (history["matchday"] == 4)
            & (history["home_team"] == "AAA")
        ].copy()
        odds = pd.DataFrame(
            [
                {
                    "season_id": "100",
                    "target_matchday": 4,
                    "home_team": "AAA",
                    "away_team": "BBB",
                    "odds_1": 2.0,
                    "odds_x": 3.0,
                    "odds_2": 4.0,
                    "odds_btts_yes": 1.8,
                    "odds_btts_no": 1.9,
                }
            ]
        )
        template, keys = make_odds_template(odds)
        training = build_training_table(
            history,
            template,
            keys,
            target_results_df=targets,
        )
        self.assertEqual(len(training), 1)
        self.assertEqual(int(training.iloc[0]["feature_cutoff_matchday"]), 2)
        self.assertEqual(float(training.iloc[0]["odds_btts_yes"]), 1.8)

    def test_migration_is_reversible_without_deleting_rows(self) -> None:
        root = Path(__file__).resolve().parents[1]
        up = (root / "migrations" / "001_fresh_odds_up.sql").read_text(encoding="utf-8")
        down = (root / "migrations" / "001_fresh_odds_down.sql").read_text(encoding="utf-8")
        self.assertIn("RENAME TO %I", up)
        self.assertIn("v1_", up)
        self.assertIn("rollback_v2_match_results", down)
        self.assertNotIn("DROP TABLE", down.upper())

    def test_existing_model_can_be_scored_on_same_fresh_holdout(self) -> None:
        root = Path(__file__).resolve().parents[1]
        history = _results()
        targets = history[history["matchday"] == 4].copy()
        template, keys = make_odds_template(pd.DataFrame())
        holdout = build_training_table(
            history,
            template,
            keys,
            target_results_df=targets,
        )
        comparison = evaluate_saved_model_bundle(
            root / "models" / "btts_model.joblib",
            root / "models" / "btts_feature_columns.json",
            holdout,
        )
        self.assertEqual(comparison.iloc[0]["model"], "ExistingProductionModel")
        self.assertIn("accuracy", comparison.columns)


if __name__ == "__main__":
    unittest.main()
