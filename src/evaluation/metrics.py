"""Proper scoring rules and uncertainty calibration metrics for F1 forecasting.

Week 1 Hands-On Module
----------------------
Implement each function from first principles before wiring it into
`src/evaluation/run_week1_benchmark.py`. Run the TDD suite as you go:

    python -m unittest tests/test_week1_evaluation.py -v

Why these four metrics matter:
1. `binary_brier_score`: Proper scoring rule for binary events (Win, Podium, Top-10, DNF).
2. `multiclass_log_loss`: Sharp penalty on overconfident wrong winner picks (mirrors betting/market edge).
3. `ranked_probability_score`: Ordinal scoring rule for finishing positions 1..K—unlike log-loss,
   predicting P2 when a driver finishes P1 is penalized far less than predicting P18.
4. `interval_coverage`: Checks calibration vs. sharpness of Monte Carlo intervals (e.g., P10-P90
   should contain ~80% of actual outcomes, with ~10% falling below P10 and ~10% above P90).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def binary_brier_score(
    y_true: Sequence[int | float | bool] | np.ndarray,
    p_pred: Sequence[float] | np.ndarray,
) -> float:
    """Compute the mean Brier Score for binary probability predictions.

    Formula:
        BS = (1 / N) * sum_{i=1..N} (p_i - y_i)^2

    Properties to verify:
        - Lower is better (0.0 = perfect deterministic forecast, 0.25 = constant 0.50 guess).
        - Raise ValueError if inputs are empty or have mismatched lengths.
        - Raise ValueError if any probability in `p_pred` is outside [0, 1] (or NaN).

    Args:
        y_true: Binary outcomes in {0, 1} (or booleans).
        p_pred: Predicted probabilities in [0.0, 1.0].

    Returns:
        Mean Brier score as a Python float.
    """
    # TODO (Week 1): Implement binary_brier_score from scratch using NumPy.
    raise NotImplementedError("Week 1 TODO: implement binary_brier_score")


def multiclass_log_loss(
    winner_indices: Sequence[int] | np.ndarray,
    race_prob_dists: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute mean categorical cross-entropy (Log-Loss) across R single-winner races.

    Formula:
        LogLoss = -(1 / R) * sum_{r=1..R} ln(clip(p_{r, y_r}, eps, 1.0))

    Why `race_prob_dists` is a sequence of 1D arrays:
        F1 grid sizes vary across seasons/weekends (19, 20, or 22 starters). Accepting a
        sequence of 1D arrays (or a 2D array when field sizes match) handles variable grids cleanly.

    Edge cases to handle:
        - Raise ValueError if `winner_indices` and `race_prob_dists` are empty or differ in length.
        - For each race, normalize `probs` by `probs.sum()` if its sum is > 0 so tiny Monte Carlo
          rounding errors don't bias log-loss; if sum <= 0, fall back to a uniform distribution.
        - Validate `0 <= winner_idx < len(probs)`.
        - Clip the winning driver's probability to `[eps, 1.0]` before taking `np.log` so a 0%
          prediction never produces `inf` or `nan`.

    Args:
        winner_indices: 0-indexed index of the actual race winner inside each race's array.
        race_prob_dists: Sequence of length R; element r is a 1D probability vector over entrants.
        eps: Numerical floor for probability clipping before natural log.

    Returns:
        Mean natural-log loss across all R races as a Python float.
    """
    # TODO (Week 1): Implement multiclass_log_loss.
    raise NotImplementedError("Week 1 TODO: implement multiclass_log_loss")


def ranked_probability_score(
    actual_positions: Sequence[int] | np.ndarray,
    finish_prob_dists: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
) -> float:
    """Compute mean Ranked Probability Score (RPS) over ordinal finishing positions 1..K.

    For a single driver-race entry with K possible finishing positions:
        - Let p = [p_1, p_2, ..., p_K] be the predicted finish-position distribution (normalized).
        - Let F_k = sum_{j=1..k} p_j be the predicted cumulative probability of finishing <= k.
        - Let O_k = 1 if actual_pos <= k else 0 be the actual cumulative step function.
        - RPS_i = (1 / (K - 1)) * sum_{k=1..K-1} (F_k - O_k)^2

    Key intuition:
        - Bounded in [0.0, 1.0]; lower is better.
        - Strictly proper AND distance-sensitive: predicting P2 when actual is P1 yields a much
          lower RPS than predicting P10 when actual is P1.

    Edge cases to handle:
        - Raise ValueError if inputs are empty, mismatched in length, or any distribution has K < 2.
        - Normalize each distribution so it sums to 1.0 (uniform fallback if sum <= 0).
        - Clamp `actual_pos` into `[1, K]` (integers) in case a DNF classification exceeds K.

    Args:
        actual_positions: 1-indexed actual finishing positions (e.g., 1 = winner, 20 = P20).
        finish_prob_dists: Sequence of 1D arrays; entry i has length K_i with P(Finish == j+1).

    Returns:
        Mean RPS across all driver-race entries as a Python float.
    """
    # TODO (Week 1): Implement ranked_probability_score using np.cumsum.
    raise NotImplementedError("Week 1 TODO: implement ranked_probability_score")


def interval_coverage(
    y_true: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Audit calibration and sharpness of prediction intervals (e.g., P10-P90).

    For a nominal 80% interval (P10 to P90):
        - Well-calibrated `coverage` should be close to 0.80.
        - Well-calibrated tails should be roughly balanced: `below_rate ~= 0.10`, `above_rate ~= 0.10`.
        - `mean_width` measures sharpness: among two well-calibrated models, narrower intervals win.

    Edge cases to handle:
        - Raise ValueError if inputs are empty or lengths do not match.
        - Raise ValueError if any `lower > upper`.

    Args:
        y_true: Observed actual values (e.g., actual season points or actual finish positions).
        lower: Lower interval bounds (e.g., PointsP10 / FinishP10).
        upper: Upper interval bounds (e.g., PointsP90 / FinishP90).

    Returns:
        Dictionary with keys:
            - "coverage": float in [0, 1]  -> mean((y >= lower) & (y <= upper))
            - "below_rate": float in [0, 1] -> mean(y < lower)
            - "above_rate": float in [0, 1] -> mean(y > upper)
            - "mean_width": float >= 0      -> mean(upper - lower)
    """
    # TODO (Week 1): Implement interval_coverage.
    raise NotImplementedError("Week 1 TODO: implement interval_coverage")
