"""Naive baseline predictors to benchmark v2.0 ML models on identical 2021-2026 splits.

Week 1 Hands-On Module
----------------------
Never trust an ML model's headline MAE or R^2 until you know how much lift it actually
achieves over dead-simple heuristics. Implement these three baselines using the same
higher-is-better standardized race-score convention as `src/features/ratings.py`:

    score = ((field_size + 1) / 2.0 - pos) / (field_size / 3.2)

That shared scale lets us feed baseline scores into the exact same Monte Carlo simulator
as v2.0 models so we can compare BOTH point accuracy (MAE, Spearman) AND probabilistic
scoring (Log-Loss, Brier, RPS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def position_to_score(pos: np.ndarray | pd.Series, field_size: int | np.ndarray | pd.Series) -> np.ndarray:
    """Convert 1-indexed grid/finish positions into v2.0's zero-centered higher-is-better score."""
    pos_arr = np.asarray(pos, dtype=float)
    fs_arr = np.maximum(np.asarray(field_size, dtype=float), 2.0)
    return ((fs_arr + 1.0) / 2.0 - pos_arr) / (fs_arr / 3.2)


def predict_grid_order_baseline(race_df: pd.DataFrame) -> np.ndarray:
    """Baseline 1 (Post-Qualifying): predict race outcome strictly from Starting Grid.

    Expected input columns:
        - `GridPosition`: numeric starting position (1 = pole).
        - Optional `FieldSize`: number of starters (fallback to `len(race_df)`).

    Behavior:
        - Return a 1D float NumPy array aligned with `race_df`'s row order.
        - Higher score = better predicted finish (P1 > P2 > ... > P20).
        - Fill any missing `GridPosition` with `field_size`.
        - Hint: you can reuse `position_to_score(...)` above!
    """
    # TODO (Week 1): Implement Baseline 1 (Grid-Order baseline).
    raise NotImplementedError("Week 1 TODO: implement predict_grid_order_baseline")


def predict_rolling_finish_baseline(
    race_results_df: pd.DataFrame,
    window: int = 5,
) -> pd.DataFrame:
    """Baseline 2 (Pre-Weekend): strictly lagged rolling mean finish score per driver.

    Expected input columns:
        - `Year`, `Round`, `Driver`, `Position`, `FieldSize`

    Strict zero-leakage requirement:
        - Sort chronologically by `["Year", "Round"]` BEFORE computing rolling stats.
        - Convert each historical race's `Position` (filling missing with `FieldSize`) into a
          higher-is-better score via `position_to_score(...)`.
        - Group by `Driver` and apply `.shift(1)` BEFORE `.rolling(window=window, min_periods=1).mean()`
          so race (Year, Round) NEVER sees its own outcome or any future race.
        - For a driver's very first race (no prior starts -> NaN after shift), fill with `0.0`
          (neutral midfield prior).

    Returns:
        DataFrame with columns `["Year", "Round", "Driver", "BaselineScore"]`.
    """
    # TODO (Week 1): Implement Baseline 2 (strictly lagged rolling finish baseline).
    raise NotImplementedError("Week 1 TODO: implement predict_rolling_finish_baseline")


def predict_pure_car_pace_baseline(race_features_df: pd.DataFrame) -> np.ndarray:
    """Baseline 3 (Pre-Weekend): constructor pace ONLY (zero driver-skill features).

    Purpose:
        Directly isolates how much predictive lift the driver-skill ratings, track DNA,
        and gradient-boosted ensemble actually add over knowing only how fast the car is.

    Formula (mirrors `car_composite` in `src/features/ratings.py` line 247):
        score = 0.55 * team_race_pace + 0.45 * team_quali_pace

    Behavior:
        - Fill missing values with 0.0.
        - Teammates in the same race must receive identical scores.
        - Return a 1D float NumPy array aligned with `race_features_df`.
    """
    # TODO (Week 1): Implement Baseline 3 (Pure Constructor Pace baseline).
    raise NotImplementedError("Week 1 TODO: implement predict_pure_car_pace_baseline")
