"""2027 F1 Championship forecasting (Drivers & Constructors) + interactive What-If engine."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.ratings import RatingState, build_chronological_race_features
from src.models.simulator import simulate_season
from src.models.train_model import RaceEnsembleModel, load_model, run_training_and_validation
from src.utils.config import (
    CALENDAR_2027,
    FORECAST_YEAR,
    GRID_2027,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    classify_circuit,
)


def build_2027_rating_state(raw_df: pd.DataFrame) -> tuple[RatingState, dict[str, float]]:
    """Replay 2018-2026 chronologically and apply inter-season transition to 2027."""
    _, state = build_chronological_race_features(raw_df)
    state.start_new_season(FORECAST_YEAR)

    prev_pts = (
        raw_df[raw_df["Year"] == FORECAST_YEAR - 1]
        .groupby("Driver")["TotalWeekendPoints"]
        .sum()
        .to_dict()
    )
    return state, prev_pts


def predict_2027_championship(
    model: RaceEnsembleModel,
    base_state: RatingState,
    prev_year_points: dict[str, float],
    team_pace_adjustments: dict[str, float] | None = None,
    n_sims: int = 10_000,
    car_season_std: float = 0.27,
    driver_season_std: float = 0.14,
    seed: int = 2027,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate 2027 Drivers' and Constructors' Championship predictions via Monte Carlo simulation.

    `team_pace_adjustments`: optional dict of {Team: delta_z} for interactive What-If testing
    (e.g., {"Ferrari": +0.35, "McLaren": +0.20}).
    """
    state = copy.deepcopy(base_state)
    if team_pace_adjustments:
        for team, delta in team_pace_adjustments.items():
            state.team_race_pace[team] += float(delta)
            state.team_quali_pace[team] += float(delta)

    grid_rows = []
    for entry in GRID_2027:
        drv = entry["Driver"]
        team = entry["Team"]
        snap = state.snapshot_features(drv, team, "balanced", FORECAST_YEAR, 1, len(CALENDAR_2027))
        grid_rows.append(
            {
                "Driver": drv,
                "Team": team,
                "PrevYearPoints": float(prev_year_points.get(drv, 0.0)),
                "CareerStarts": int(state.driver_starts[drv]),
                "DriverSkill": round(snap["driver_skill"], 4),
                "TeamPace": round(snap["team_race_pace"], 4),
            }
        )
    grid_df = pd.DataFrame(grid_rows)

    total_rounds = len(CALENDAR_2027)
    round_preds = []
    for rnd_info in CALENDAR_2027:
        rnd_num = int(rnd_info["Round"])
        ctype = classify_circuit(rnd_info["CircuitId"])
        feat_rows = [
            state.snapshot_features(
                driver=g["Driver"],
                team=g["Team"],
                circuit_type=ctype,
                year=FORECAST_YEAR,
                round_num=rnd_num,
                total_rounds=total_rounds,
            )
            for _, g in grid_df.iterrows()
        ]
        X_rnd = pd.DataFrame(feat_rows)
        round_preds.append(
            {
                "Round": rnd_num,
                "HasSprint": bool(rnd_info["HasSprint"]),
                "scores": model.predict_race_score(X_rnd),
                "dnf_probs": model.predict_dnf_prob(X_rnd),
            }
        )

    return simulate_season(
        round_predictions=round_preds,
        grid_df=grid_df,
        race_noise_std=model.race_noise_std,
        car_season_std=car_season_std,
        driver_season_std=driver_season_std,
        n_sims=n_sims,
        seed=seed,
    )


def run_prediction_pipeline(n_sims: int = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load trained model & historical data, simulate 2027 season, and save outputs."""
    raw_path = PROCESSED_DIR / "race_results_2018_2026.csv"
    model_path = MODELS_DIR / "race_ensemble_model.pkl"

    if not model_path.exists():
        run_training_and_validation()

    raw_df = pd.read_csv(raw_path)
    model = load_model(model_path)
    state_2027, prev_pts = build_2027_rating_state(raw_df)

    driver_pred_df, constructor_pred_df = predict_2027_championship(
        model, state_2027, prev_pts, n_sims=n_sims
    )

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    driver_pred_df.to_csv(PREDICTIONS_DIR / "2027_championship_predictions.csv", index=False)
    constructor_pred_df.to_csv(PREDICTIONS_DIR / "2027_constructor_predictions.csv", index=False)

    # Write clean UTF-8 summary report
    metrics_path = MODELS_DIR / "model_metrics.csv"
    metrics = pd.read_csv(metrics_path).iloc[0].to_dict() if metrics_path.exists() else {}

    summary_lines = [
        "=" * 74,
        "              2027 F1 WORLD CHAMPIONSHIP FORECAST (10,000 SIMS)",
        "=" * 74,
        f"Walk-Forward Race Pos MAE (2021-2026):      {metrics.get('race_pos_mae', 0.0):.2f} positions",
        f"Walk-Forward Race Spearman:                 {metrics.get('race_spearman', 0.0):.4f}",
        f"Walk-Forward Pre-Season Champ MAE:          {metrics.get('preseason_champ_mae', 0.0):.1f} pts",
        f"Walk-Forward Mid-Season (R5) Champ MAE:     {metrics.get('round5_champ_mae', 0.0):.1f} pts",
        f"Walk-Forward Mid-Season (R5) Champ R2:      {metrics.get('round5_champ_r2', 0.0):.4f}",
        "",
        "TOP 10 DRIVERS (2027 PREDICTED):",
        "-" * 74,
        driver_pred_df[
            [
                "PredictedPosition",
                "Driver",
                "Team",
                "ExpectedPoints",
                "PointsP10",
                "PointsP90",
                "WinProbability",
                "PrevYearPoints",
            ]
        ]
        .head(10)
        .to_string(index=False),
        "",
        "CONSTRUCTORS' CHAMPIONSHIP (2027 PREDICTED):",
        "-" * 74,
        constructor_pred_df[
            [
                "PredictedPosition",
                "Team",
                "ExpectedPoints",
                "PointsP10",
                "PointsP90",
                "WinProbability",
            ]
        ].to_string(index=False),
        "",
        "=" * 74,
        f"FAVORITE: {driver_pred_df.iloc[0]['Driver']} ({driver_pred_df.iloc[0]['Team']}) "
        f"- {driver_pred_df.iloc[0]['ExpectedPoints']:.1f} pts ({driver_pred_df.iloc[0]['WinProbability']:.1f}%)",
        "=" * 74,
    ]
    (PREDICTIONS_DIR / "prediction_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    print("\n".join(summary_lines))
    return driver_pred_df, constructor_pred_df


if __name__ == "__main__":
    run_prediction_pipeline()
