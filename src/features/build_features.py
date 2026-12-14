"""Leak-free feature pipeline for both race-level modeling and season summaries."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.ratings import (
    RACE_FEATURE_COLS,
    build_chronological_race_features,
    export_rating_tables,
)
from src.utils.config import GRID_2027, PROCESSED_DIR

# Exported for downstream modules
FEATURE_COLS = RACE_FEATURE_COLS


def build_driver_season_summary(race_results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build clean per-driver, per-season summary table with accurate DNF & Sprint stats.
    Also attaches strictly lagged prior-season features (never leaking current year).
    """
    rows = []
    for (year, driver), g in race_results_df.groupby(["Year", "Driver"], sort=True):
        total_races = len(g)
        gp_points = float(g["Points"].sum())
        sprint_points = float(g.get("SprintPoints", pd.Series(0.0, index=g.index)).sum())
        total_points = gp_points + sprint_points
        avg_points = total_points / total_races if total_races > 0 else 0.0

        finished = g[~g["IsDNF"].astype(bool)]
        avg_finish = float(g["Position"].mean())
        avg_grid = float(g["GridPosition"].mean())
        podiums = int((g["Position"] <= 3).sum())
        wins = int((g["Position"] == 1).sum())
        dnfs = int(g["IsDNF"].astype(bool).sum())
        mech_dnfs = int(g["IsMechanicalDNF"].astype(bool).sum())

        clean_pos_change = finished[~finished["IsPitLaneStart"].astype(bool)]
        if not clean_pos_change.empty:
            avg_pos_change = float(
                (clean_pos_change["GridPosition"] - clean_pos_change["Position"]).mean()
            )
        else:
            avg_pos_change = 0.0

        team = g["Team"].mode().iloc[0] if not g["Team"].mode().empty else "Unknown"
        avg_quali_gap = float(g["QualiPctGapToPole"].mean()) if g["QualiPctGapToPole"].notna().any() else np.nan

        rows.append(
            {
                "Year": int(year),
                "Driver": driver,
                "Team": team,
                "TotalRaces": total_races,
                "GPPoints": gp_points,
                "SprintPoints": sprint_points,
                "TotalPoints": total_points,
                "AvgPoints": avg_points,
                "AvgFinish": avg_finish,
                "AvgGrid": avg_grid,
                "AvgQualiPctGapToPole": avg_quali_gap,
                "Podiums": podiums,
                "Wins": wins,
                "PodiumRate": podiums / total_races if total_races else 0.0,
                "WinRate": wins / total_races if total_races else 0.0,
                "DNFs": dnfs,
                "MechanicalDNFs": mech_dnfs,
                "DNFRate": dnfs / total_races if total_races else 0.0,
                "AvgPositionChange": avg_pos_change,
            }
        )

    summary = pd.DataFrame(rows).sort_values(["Driver", "Year"]).reset_index(drop=True)

    # Strictly lagged rolling/previous features (shifted BEFORE rolling -> zero leakage!)
    grp = summary.groupby("Driver")
    summary["PrevYearPoints"] = grp["TotalPoints"].shift(1).fillna(0.0)
    summary["PrevYearPodiums"] = grp["Podiums"].shift(1).fillna(0.0)
    summary["PrevRollingAvgPoints"] = (
        grp["TotalPoints"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
        .fillna(0.0)
    )
    summary["PrevRollingPodiumRate"] = (
        grp["PodiumRate"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
        .fillna(0.0)
    )

    return summary.sort_values(["Year", "TotalPoints"], ascending=[True, False]).reset_index(
        drop=True
    )


def prepare_race_training_data(
    race_features_df: pd.DataFrame, min_train_year: int = 2019
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Return leak-free feature matrix X, race-score target y_score, and DNF target y_dnf.
    Drops the burn-in year (2018) so ratings are warm before model fitting.
    """
    usable = race_features_df[race_features_df["Year"] >= min_train_year].copy()
    X = usable[RACE_FEATURE_COLS].fillna(0.0)
    y_score = usable["TargetRaceScore"]
    y_dnf = usable["TargetIsDNF"]
    return X, y_score, y_dnf


def run_feature_pipeline(
    input_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full leak-free feature engineering pipeline and persist processed CSVs."""
    src_path = input_path or (PROCESSED_DIR / "race_results_2018_2026.csv")
    if not src_path.exists():
        raise FileNotFoundError(
            f"Raw merged race data not found at {src_path}. Run `python src/data/fetch_data.py` first."
        )

    raw_df = pd.read_csv(src_path)
    race_features_df, final_state = build_chronological_race_features(raw_df)
    season_summary_df = build_driver_season_summary(raw_df)
    driver_ratings_df, constructor_ratings_df = export_rating_tables(final_state, GRID_2027)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    race_features_df.to_csv(PROCESSED_DIR / "race_features.csv", index=False)
    season_summary_df.to_csv(PROCESSED_DIR / "driver_features.csv", index=False)
    driver_ratings_df.to_csv(PROCESSED_DIR / "driver_ratings.csv", index=False)
    constructor_ratings_df.to_csv(PROCESSED_DIR / "constructor_ratings.csv", index=False)

    print(f"Built {len(race_features_df)} leak-free race-level feature rows ({raw_df['Year'].min()}-{raw_df['Year'].max()})")
    print(f"Built {len(season_summary_df)} driver-season summary rows")
    print(f"Exported {len(driver_ratings_df)} driver ratings and {len(constructor_ratings_df)} constructor ratings")
    return race_features_df, season_summary_df, driver_ratings_df, constructor_ratings_df


if __name__ == "__main__":
    run_feature_pipeline()
