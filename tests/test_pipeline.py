"""Automated tests verifying zero data leakage, accurate DNF/grid parsing, and simulator invariants."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features.build_features import build_driver_season_summary
from src.features.ratings import (
    RACE_FEATURE_COLS,
    build_chronological_race_features,
)
from src.models.simulator import simulate_season
from src.utils.config import (
    normalize_driver_name,
    normalize_team_name,
    parse_dnf_status,
)


def _make_synthetic_races() -> pd.DataFrame:
    """Create a tiny two-season synthetic dataset to test leakage & rating separation."""
    rows = []
    # Team A is dominant in 2024; Driver A1 beats Driver A2 cleanly.
    # In 2025, Driver A1 moves to slower Team B; Driver C1 takes A1's seat in fast Team A.
    for yr in (2024, 2025):
        for rnd in range(1, 5):
            if yr == 2024:
                entries = [
                    ("Driver A1", "Team A", 1, 1, 0.0, 25.0, "Finished", False),
                    ("Driver A2", "Team A", 2, 2, 0.3, 18.0, "Finished", False),
                    ("Driver B1", "Team B", 3, 3, 1.2, 15.0, "Finished", False),
                    ("Driver B2", "Team B", 4, 4, 1.6, 12.0, "Engine", True),
                ]
            else:
                entries = [
                    ("Driver A2", "Team A", 1, 1, 0.0, 25.0, "Finished", False),
                    ("Driver C1", "Team A", 2, 2, 0.25, 18.0, "Finished", False),
                    ("Driver A1", "Team B", 3, 3, 1.1, 15.0, "Finished", False),
                    ("Driver B2", "Team B", 4, 4, 1.7, 12.0, "Finished", False),
                ]
            for drv, team, pos, grid, qgap, pts, status, is_dnf in entries:
                is_d, is_m = parse_dnf_status(status, "R" if is_dnf else str(pos))
                rows.append(
                    {
                        "Year": yr,
                        "Round": rnd,
                        "Race": f"GP {rnd}",
                        "Date": f"{yr}-03-0{rnd}",
                        "CircuitId": "bahrain",
                        "CircuitType": "balanced",
                        "Driver": drv,
                        "Team": team,
                        "Position": float(pos),
                        "GridPosition": float(grid),
                        "IsPitLaneStart": False,
                        "Points": 0.0 if is_d else pts,
                        "SprintPoints": 0.0,
                        "TotalWeekendPoints": 0.0 if is_d else pts,
                        "HasSprint": False,
                        "Status": status,
                        "IsDNF": is_d,
                        "IsMechanicalDNF": is_m,
                        "QualiPosition": float(grid),
                        "QualiPctGapToPole": qgap,
                        "FieldSize": 4,
                    }
                )
    return pd.DataFrame(rows)


class TestF1PipelineIntegrity(unittest.TestCase):
    def test_dnf_status_parsing(self):
        self.assertEqual(parse_dnf_status("Finished", "1"), (False, False))
        self.assertEqual(parse_dnf_status("+1 Lap", "14"), (False, False))
        self.assertEqual(parse_dnf_status("Lapped", "15"), (False, False))
        self.assertEqual(parse_dnf_status("Engine", "R"), (True, True))
        self.assertEqual(parse_dnf_status("Hydraulics", "R"), (True, True))
        self.assertEqual(parse_dnf_status("Retired", "R"), (True, True))
        self.assertEqual(parse_dnf_status("Collision", "R"), (True, False))
        self.assertEqual(parse_dnf_status("Accident", "R"), (True, False))

    def test_canonical_normalization(self):
        self.assertEqual(normalize_team_name("Kick Sauber"), "Audi")
        self.assertEqual(normalize_team_name("Alfa Romeo"), "Audi")
        self.assertEqual(normalize_team_name("AlphaTauri"), "Racing Bulls")
        self.assertEqual(normalize_team_name("RB"), "Racing Bulls")
        self.assertEqual(normalize_team_name("Renault"), "Alpine")
        self.assertEqual(normalize_driver_name("Andrea Kimi Antonelli"), "Kimi Antonelli")
        self.assertEqual(normalize_driver_name("Nico Hülkenberg"), "Nico Hulkenberg")

    def test_chronological_features_have_zero_future_leakage(self):
        base_df = _make_synthetic_races()
        f_orig, _ = build_chronological_race_features(base_df)

        # Mutate the final race (2025 Round 4) wildly; NO earlier race's features may change
        mutated = base_df.copy()
        mask_last = (mutated["Year"] == 2025) & (mutated["Round"] == 4)
        mutated.loc[mask_last, "Position"] = 4.0
        mutated.loc[mask_last, "Points"] = 0.0
        mutated.loc[mask_last, "TotalWeekendPoints"] = 0.0
        f_mut, _ = build_chronological_race_features(mutated)

        before_last = ~((f_orig["Year"] == 2025) & (f_orig["Round"] == 4))
        pd.testing.assert_frame_equal(
            f_orig.loc[before_last, RACE_FEATURE_COLS].reset_index(drop=True),
            f_mut.loc[before_last, RACE_FEATURE_COLS].reset_index(drop=True),
        )

    def test_driver_skill_separates_from_car_pace_on_team_switch(self):
        df = _make_synthetic_races()
        feats, _ = build_chronological_race_features(df)

        # At 2025 Round 1, Driver A1 moved from fast Team A to slower Team B.
        # Driver A1 should still have higher driver_skill than Driver A2,
        # while Driver A1's team_race_pace must reflect Team B (lower than Team A)!
        r1_2025 = feats[(feats["Year"] == 2025) & (feats["Round"] == 1)].set_index("Driver")
        self.assertGreater(
            r1_2025.loc["Driver A1", "driver_skill"],
            r1_2025.loc["Driver A2", "driver_skill"],
        )
        self.assertLess(
            r1_2025.loc["Driver A1", "team_race_pace"],
            r1_2025.loc["Driver A2", "team_race_pace"],
        )

    def test_season_summary_rolling_features_are_lagged(self):
        df = _make_synthetic_races()
        summary = build_driver_season_summary(df)
        yr2024 = summary[summary["Year"] == 2024]
        # In the first available year, lagged rolling/previous points must be 0 (not same-season points)
        self.assertTrue((yr2024["PrevYearPoints"] == 0.0).all())
        self.assertTrue((yr2024["PrevRollingAvgPoints"] == 0.0).all())

    def test_monte_carlo_simulator_invariants(self):
        grid = pd.DataFrame(
            [
                {"Driver": "Fast1", "Team": "TopTeam"},
                {"Driver": "Fast2", "Team": "TopTeam"},
                {"Driver": "Slow1", "Team": "BackTeam"},
                {"Driver": "Slow2", "Team": "BackTeam"},
            ]
        )
        rounds = [
            {
                "Round": r,
                "HasSprint": r % 2 == 0,
                "scores": np.array([1.8, 1.3, -0.8, -1.2]),
                "dnf_probs": np.array([0.05, 0.05, 0.12, 0.15]),
            }
            for r in range(1, 11)
        ]
        drv_pred, cons_pred = simulate_season(rounds, grid, n_sims=2000, seed=7)

        # Win probabilities must sum to 100%
        self.assertAlmostEqual(drv_pred["WinProbability"].sum(), 100.0, places=4)
        self.assertAlmostEqual(cons_pred["WinProbability"].sum(), 100.0, places=4)
        # Points strictly non-negative and P10 <= P50 <= P90
        self.assertTrue((drv_pred["ExpectedPoints"] >= 0.0).all())
        self.assertTrue((drv_pred["PointsP10"] <= drv_pred["PointsP50"]).all())
        self.assertTrue((drv_pred["PointsP50"] <= drv_pred["PointsP90"]).all())
        # Fastest driver and team should lead expected points
        self.assertEqual(drv_pred.iloc[0]["Driver"], "Fast1")
        self.assertEqual(cons_pred.iloc[0]["Team"], "TopTeam")

    def test_dashboard_artifacts_and_live_whatif_contract(self):
        """Verify all CSVs & columns expected by app.py exist and live What-If simulation runs."""
        from src.models.predict import build_2027_rating_state, predict_2027_championship
        from src.models.train_model import load_model
        from src.utils.config import MODELS_DIR, PREDICTIONS_DIR, PROCESSED_DIR

        expected_files = {
            PREDICTIONS_DIR / "2027_championship_predictions.csv": [
                "PredictedPosition", "Driver", "Team", "ExpectedPoints",
                "PointsP10", "PointsP50", "PointsP90", "WinProbability",
                "Top3Probability", "ExpectedWins", "ExpectedPodiums", "PrevYearPoints",
            ],
            PREDICTIONS_DIR / "2027_constructor_predictions.csv": [
                "PredictedPosition", "Team", "ExpectedPoints", "PointsP10", "PointsP90", "WinProbability",
            ],
            PREDICTIONS_DIR / "2026_backtest_evolution.csv": [
                "CheckpointRound", "Driver", "Team", "ExpectedPoints",
                "Actual2026Points", "Actual2026Position", "WinProbability",
            ],
            PREDICTIONS_DIR / "walk_forward_validation.csv": [
                "Year", "IsRegReset", "PreseasonChampMAE", "Round5ChampMAE", "Round5Spearman",
            ],
            PROCESSED_DIR / "driver_ratings.csv": [
                "Driver", "Team", "DriverSkill", "QualiSkill", "RaceSkill", "TeamPace", "CareerStartsTracked",
            ],
            PROCESSED_DIR / "constructor_ratings.csv": [
                "Team", "TeamRacePace", "TeamQualiPace", "TeamDNFRate",
            ],
            MODELS_DIR / "model_metrics.csv": [
                "race_pos_mae", "race_spearman", "round5_champ_mae", "round5_champ_r2",
            ],
            MODELS_DIR / "feature_importance.csv": [
                "feature", "importance_mean", "importance_std",
            ],
        }
        for path, cols in expected_files.items():
            self.assertTrue(path.exists(), f"Missing dashboard artifact: {path}")
            df = pd.read_csv(path)
            self.assertGreater(len(df), 0, f"Empty dashboard artifact: {path}")
            for c in cols:
                self.assertIn(c, df.columns, f"Missing column {c} in {path}")

        # Verify portable model loading + live What-If shift actually lifts Ferrari's expected points
        raw_df = pd.read_csv(PROCESSED_DIR / "race_results_2018_2026.csv")
        model = load_model(MODELS_DIR / "race_ensemble_model.pkl")
        state_2027, prev_pts = build_2027_rating_state(raw_df)
        base_d, base_c = predict_2027_championship(model, state_2027, prev_pts, n_sims=500, seed=99)
        boost_d, boost_c = predict_2027_championship(
            model, state_2027, prev_pts, team_pace_adjustments={"Ferrari": 0.5}, n_sims=500, seed=99
        )
        ferrari_base = float(base_c.loc[base_c["Team"] == "Ferrari", "ExpectedPoints"].iloc[0])
        ferrari_boost = float(boost_c.loc[boost_c["Team"] == "Ferrari", "ExpectedPoints"].iloc[0])
        self.assertGreater(ferrari_boost, ferrari_base + 40.0)
        self.assertAlmostEqual(base_d["WinProbability"].sum(), 100.0, places=3)

    def test_per_race_predictor_physics_and_circuit_dna(self):
        """Verify per-race overtaking physics (Monaco vs Spa), wet weather DNF lift, and 2027 circuits."""
        from src.models.predict import build_2027_rating_state
        from src.models.race_predictor import load_per_race_model, predict_single_race
        from src.utils.config import (
            CALENDAR_2027,
            CIRCUIT_PROFILES,
            FORECAST_YEAR,
            GRID_2027,
            MODELS_DIR,
            PREDICTIONS_DIR,
            PROCESSED_DIR,
        )

        # Every 2027 calendar circuit must have a dedicated engineering profile
        for rnd in CALENDAR_2027:
            self.assertIn(rnd["CircuitId"], CIRCUIT_PROFILES, f"Missing circuit DNA for {rnd['CircuitId']}")

        summary_path = PREDICTIONS_DIR / "per_race_backtest_summary.csv"
        self.assertTrue(summary_path.exists())
        summary_df = pd.read_csv(summary_path)
        self.assertEqual(len(summary_df), 2)
        # Post-Qualifying accuracy must outperform Pre-Weekend on strict out-of-time MAE
        pre_mae = float(summary_df.loc[summary_df["Mode"].str.contains("Pre-Weekend"), "PosMAE"].iloc[0])
        post_mae = float(summary_df.loc[summary_df["Mode"].str.contains("Post-Qualifying"), "PosMAE"].iloc[0])
        self.assertLess(post_mae, pre_mae)

        raw_df = pd.read_csv(PROCESSED_DIR / "race_results_2018_2026.csv")
        state_2027, _ = build_2027_rating_state(raw_df)
        bundle = load_per_race_model(MODELS_DIR / "per_race_model.pkl")

        # Physics check 1: Back-of-grid penalty (P16) traps Verstappen worse at Monaco than at Spa
        penalty_grid = {g["Driver"]: i + 1 for i, g in enumerate(GRID_2027)}
        penalty_grid["Max Verstappen"] = 16
        monaco_pred, _ = predict_single_race(
            bundle, state_2027, GRID_2027, "monaco", FORECAST_YEAR, 8, mode="post_quali",
            custom_grid=penalty_grid, n_sims=2000, seed=42
        )
        spa_pred, _ = predict_single_race(
            bundle, state_2027, GRID_2027, "spa", FORECAST_YEAR, 12, mode="post_quali",
            custom_grid=penalty_grid, n_sims=2000, seed=42
        )
        ver_monaco_exp = float(monaco_pred.loc[monaco_pred["Driver"] == "Max Verstappen", "ExpectedFinish"].iloc[0])
        ver_spa_exp = float(spa_pred.loc[spa_pred["Driver"] == "Max Verstappen", "ExpectedFinish"].iloc[0])
        self.assertGreater(ver_monaco_exp, ver_spa_exp)

        # Physics check 2: Wet weather increases DNF risk and probabilities sum properly
        dry_pred, _ = predict_single_race(
            bundle, state_2027, GRID_2027, "silverstone", FORECAST_YEAR, 11, weather="Dry", n_sims=2000, seed=7
        )
        wet_pred, _ = predict_single_race(
            bundle, state_2027, GRID_2027, "silverstone", FORECAST_YEAR, 11, weather="Wet", n_sims=2000, seed=7
        )
        self.assertGreater(wet_pred["DNFProb"].mean(), dry_pred["DNFProb"].mean())
        self.assertAlmostEqual(dry_pred["WinProb"].sum(), 100.0, places=1)


if __name__ == "__main__":
    unittest.main()
