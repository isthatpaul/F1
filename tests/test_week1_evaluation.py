"""Week 1 TDD Verification Suite: Proper Scoring Rules, Calibration & Naive Baselines.

Run this fast suite (< 1s) while implementing `src/evaluation/metrics.py` and
`src/evaluation/baselines.py`:

    python -m unittest tests/test_week1_evaluation.py -v

All tests start RED (`NotImplementedError`) and should turn GREEN one by one
as you build each function from first principles.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from src.evaluation.baselines import (
    predict_grid_order_baseline,
    predict_pure_car_pace_baseline,
    predict_rolling_finish_baseline,
)
from src.evaluation.metrics import (
    binary_brier_score,
    interval_coverage,
    multiclass_log_loss,
    ranked_probability_score,
)


class TestWeek1Metrics(unittest.TestCase):
    def test_binary_brier_score_known_values(self):
        # Perfect predictions -> 0.0
        self.assertAlmostEqual(binary_brier_score([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0]), 0.0, places=8)
        # Constant 0.5 predictions -> 0.25
        self.assertAlmostEqual(binary_brier_score([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.25, places=8)
        # Hand-calculated example: ((0.8-1)^2 + (0.2-0)^2 + (0.6-0)^2) / 3 = (0.04 + 0.04 + 0.36)/3
        expected = (0.04 + 0.04 + 0.36) / 3.0
        self.assertAlmostEqual(binary_brier_score([1, 0, 0], [0.8, 0.2, 0.6]), expected, places=8)

    def test_binary_brier_score_validates_inputs(self):
        with self.assertRaises(ValueError):
            binary_brier_score([], [])
        with self.assertRaises(ValueError):
            binary_brier_score([1, 0], [0.5])
        with self.assertRaises(ValueError):
            binary_brier_score([1, 0], [1.2, 0.1])
        with self.assertRaises(ValueError):
            binary_brier_score([1, 0], [-0.01, 0.5])

    def test_multiclass_log_loss_variable_grids_and_clipping(self):
        # Two races with DIFFERENT field sizes (3 cars and 4 cars)
        dists = [
            np.array([0.7, 0.2, 0.1]),        # winner = idx 0 -> -ln(0.7)
            np.array([0.1, 0.5, 0.2, 0.2]),   # winner = idx 1 -> -ln(0.5)
        ]
        expected = (-math.log(0.7) - math.log(0.5)) / 2.0
        self.assertAlmostEqual(multiclass_log_loss([0, 1], dists), expected, places=8)

        # Unnormalized inputs (e.g. Monte Carlo rounding) should be normalized cleanly
        unnorm = [np.array([7.0, 2.0, 1.0])]
        self.assertAlmostEqual(multiclass_log_loss([0], unnorm), -math.log(0.7), places=8)

        # Zero probability assigned to winner must clip safely instead of returning inf/nan
        loss_zero = multiclass_log_loss([2], [np.array([0.8, 0.2, 0.0])], eps=1e-9)
        self.assertTrue(math.isfinite(loss_zero))
        self.assertAlmostEqual(loss_zero, -math.log(1e-9), places=6)

    def test_multiclass_log_loss_validates_inputs(self):
        with self.assertRaises(ValueError):
            multiclass_log_loss([], [])
        with self.assertRaises(ValueError):
            multiclass_log_loss([0, 1], [np.array([0.5, 0.5])])
        with self.assertRaises(ValueError):
            multiclass_log_loss([5], [np.array([0.5, 0.5])])

    def test_ranked_probability_score_is_ordinal(self):
        # K = 4 positions, actual finish = P1
        perfect = np.array([1.0, 0.0, 0.0, 0.0])
        near_miss = np.array([0.0, 1.0, 0.0, 0.0])  # predicted P2
        far_miss = np.array([0.0, 0.0, 0.0, 1.0])   # predicted P4

        rps_perfect = ranked_probability_score([1], [perfect])
        rps_near = ranked_probability_score([1], [near_miss])
        rps_far = ranked_probability_score([1], [far_miss])

        self.assertAlmostEqual(rps_perfect, 0.0, places=8)
        self.assertAlmostEqual(rps_near, 1.0 / 3.0, places=8)
        self.assertAlmostEqual(rps_far, 1.0, places=8)
        # Core ordinal property: near miss is strictly better than far miss!
        self.assertLess(rps_near, rps_far)

    def test_interval_coverage_and_sharpness(self):
        # 10 observations: 8 inside, 1 below, 1 above -> exact 80% coverage
        y_true = [5, 10, 12, 15, 18, 20, 22, 25, 28, 35]
        lower = [10] * 10
        upper = [30] * 10
        res = interval_coverage(y_true, lower, upper)

        self.assertAlmostEqual(res["coverage"], 0.8, places=8)
        self.assertAlmostEqual(res["below_rate"], 0.1, places=8)
        self.assertAlmostEqual(res["above_rate"], 0.1, places=8)
        self.assertAlmostEqual(res["mean_width"], 20.0, places=8)

        with self.assertRaises(ValueError):
            interval_coverage([10.0], [15.0], [5.0])  # lower > upper


class TestWeek1Baselines(unittest.TestCase):
    def test_grid_order_baseline_ranks_pole_highest(self):
        race_df = pd.DataFrame(
            {
                "Driver": ["D_Mid", "D_Pole", "D_Back", "D_Missing"],
                "GridPosition": [10.0, 1.0, 20.0, np.nan],
                "FieldSize": [20, 20, 20, 20],
            }
        )
        scores = predict_grid_order_baseline(race_df)
        self.assertEqual(len(scores), 4)
        self.assertFalse(np.isnan(scores).any())
        # Pole > Mid > Back, and Missing falls back to FieldSize (equal to Back)
        self.assertGreater(scores[1], scores[0])
        self.assertGreater(scores[0], scores[2])
        self.assertAlmostEqual(scores[3], scores[2], places=8)

    def test_rolling_finish_baseline_has_zero_leakage_and_handles_rookies(self):
        rows = []
        for rnd, (pos_a, pos_b) in enumerate([(1, 10), (2, 12), (3, 14), (1, 16)], start=1):
            rows.append({"Year": 2025, "Round": rnd, "Driver": "Alice", "Position": float(pos_a), "FieldSize": 20})
            rows.append({"Year": 2025, "Round": rnd, "Driver": "Bob", "Position": float(pos_b), "FieldSize": 20})
        df = pd.DataFrame(rows)

        # Deliberately shuffle input rows to confirm the baseline sorts chronologically!
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        out = predict_rolling_finish_baseline(shuffled, window=3)

        # Round 1: both drivers are rookies (0 prior starts) -> neutral 0.0 prior
        r1 = out[(out["Year"] == 2025) & (out["Round"] == 1)].set_index("Driver")
        self.assertAlmostEqual(float(r1.loc["Alice", "BaselineScore"]), 0.0, places=8)
        self.assertAlmostEqual(float(r1.loc["Bob", "BaselineScore"]), 0.0, places=8)

        # Round 4: Alice consistently beat Bob in R1-R3 -> strictly higher prior score
        r4 = out[(out["Year"] == 2025) & (out["Round"] == 4)].set_index("Driver")
        self.assertGreater(float(r4.loc["Alice", "BaselineScore"]), float(r4.loc["Bob", "BaselineScore"]))

        # Leakage check: mutate Round 4 wildly; Rounds 1..3 predictions MUST NOT change
        mutated = df.copy()
        mutated.loc[mutated["Round"] == 4, "Position"] = 20.0
        out_mut = predict_rolling_finish_baseline(mutated, window=3)

        orig_r1_3 = out[out["Round"] < 4].sort_values(["Year", "Round", "Driver"]).reset_index(drop=True)
        mut_r1_3 = out_mut[out_mut["Round"] < 4].sort_values(["Year", "Round", "Driver"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(orig_r1_3, mut_r1_3)

    def test_pure_car_pace_baseline_ignores_driver_skill(self):
        df = pd.DataFrame(
            {
                "Driver": ["FastCar_A", "FastCar_B", "SlowCar_A"],
                "Team": ["Mercedes", "Mercedes", "Haas"],
                "team_race_pace": [1.0, 1.0, -0.8],
                "team_quali_pace": [0.8, 0.8, -0.6],
                "driver_skill": [0.9, -0.9, 0.5],  # must be ignored
            }
        )
        scores = predict_pure_car_pace_baseline(df)
        self.assertAlmostEqual(scores[0], scores[1], places=8)
        self.assertAlmostEqual(scores[0], 0.55 * 1.0 + 0.45 * 0.8, places=8)
        self.assertGreater(scores[0], scores[2])


if __name__ == "__main__":
    unittest.main()
