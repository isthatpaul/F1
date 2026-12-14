"""Race-level ML ensemble, walk-forward temporal validation, and 2026 dynamic backtesting.

Replaces the leaky same-season linear regression with:
1. A calibrated Ridge + HistGradientBoostingRegressor ensemble predicting race pace score
   strictly from pre-race driver & constructor ratings.
2. A calibrated LogisticRegression DNF probability model.
3. Strict walk-forward temporal validation (train on years < Y, evaluate on year Y).
4. Dynamic in-season 2026 backtesting (Round 0 -> 3 -> 6 -> 10 -> 15 -> 20 -> Final).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.build_features import run_feature_pipeline
from src.features.ratings import (
    RACE_FEATURE_COLS,
    RatingState,
    build_chronological_race_features,
)
from src.models.simulator import simulate_season
from src.utils.config import (
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    REGULATION_RESET_YEARS,
)


@dataclass
class RaceEnsembleModel:
    """Calibrated ensemble combining linear Ridge and HistGradientBoostingRegressor + DNF classifier."""

    ridge_model: Pipeline
    hgb_model: HistGradientBoostingRegressor
    dnf_model: Pipeline
    feature_cols: list[str]
    blend_weight_hgb: float = 0.55
    race_noise_std: float = 0.62

    def predict_race_score(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.feature_cols].fillna(0.0)
        p_ridge = self.ridge_model.predict(Xf)
        p_hgb = self.hgb_model.predict(Xf)
        return (1.0 - self.blend_weight_hgb) * p_ridge + self.blend_weight_hgb * p_hgb

    def predict_dnf_prob(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.feature_cols].fillna(0.0)
        probs = self.dnf_model.predict_proba(Xf)[:, 1]
        return np.clip(probs, 0.02, 0.38)


def fit_race_ensemble(
    train_df: pd.DataFrame,
    feature_cols: list[str] = RACE_FEATURE_COLS,
    blend_weight_hgb: float = 0.50,
    random_state: int = 42,
) -> RaceEnsembleModel:
    """Fit race-pace ensemble on non-DNF finishes and DNF probability model on all entries."""
    # Fit pace model on classified non-DNF finishers so random engine failures don't corrupt pace weights
    pace_df = train_df[train_df["TargetIsDNF"] == 0].copy()
    if len(pace_df) < 50:
        pace_df = train_df.copy()

    # Recency sample weights: newer seasons carry higher weight than older eras
    max_yr = int(pace_df["Year"].max())
    pace_weights = np.power(0.84, max_yr - pace_df["Year"].to_numpy(dtype=float))

    X_pace = pace_df[feature_cols].fillna(0.0)
    y_pace = pace_df["TargetRaceScore"].to_numpy(dtype=float)

    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=25.0)),
        ]
    )
    ridge.fit(X_pace, y_pace, ridge__sample_weight=pace_weights)

    hgb = HistGradientBoostingRegressor(
        max_iter=160,
        learning_rate=0.045,
        max_depth=4,
        min_samples_leaf=25,
        l2_regularization=5.0,
        random_state=random_state,
    )
    hgb.fit(X_pace, y_pace, sample_weight=pace_weights)

    # Fit DNF probability classifier on all entries
    X_all = train_df[feature_cols].fillna(0.0)
    y_dnf = train_df["TargetIsDNF"].to_numpy(dtype=int)
    dnf_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.4, max_iter=500)),
        ]
    )
    dnf_clf.fit(X_all, y_dnf)

    # Estimate empirical non-DNF race residual std for Monte Carlo calibration
    pred_in = (1.0 - blend_weight_hgb) * ridge.predict(X_pace) + blend_weight_hgb * hgb.predict(X_pace)
    # Scale up slightly (~1.12x) to reflect out-of-sample variance
    noise_std = float(np.clip(np.std(y_pace - pred_in) * 1.12, 0.45, 0.90))

    return RaceEnsembleModel(
        ridge_model=ridge,
        hgb_model=hgb,
        dnf_model=dnf_clf,
        feature_cols=list(feature_cols),
        blend_weight_hgb=blend_weight_hgb,
        race_noise_std=noise_std,
    )


def _replay_state_up_to(
    raw_df: pd.DataFrame, target_year: int, completed_rounds: int
) -> tuple[RatingState, dict[str, float], dict[str, int], dict[str, int]]:
    """
    Reconstruct exact chronological RatingState strictly up to (target_year, completed_rounds),
    plus banked points/wins/podiums from rounds 1..completed_rounds of target_year.
    """
    df = raw_df.sort_values(["Year", "Round", "Position"], na_position="last")
    state = RatingState()

    banked_pts: dict[str, float] = {}
    banked_wins: dict[str, int] = {}
    banked_pods: dict[str, int] = {}

    for (yr, rnd), race_df in df.groupby(["Year", "Round"], sort=True):
        yr_i, rnd_i = int(yr), int(rnd)
        if yr_i > target_year or (yr_i == target_year and rnd_i > completed_rounds):
            break
        state.start_new_season(yr_i)
        state.update_after_race(race_df)
        if yr_i == target_year:
            for _, row in race_df.iterrows():
                drv = row["Driver"]
                banked_pts[drv] = banked_pts.get(drv, 0.0) + float(row["TotalWeekendPoints"])
                if pd.notna(row["Position"]) and int(row["Position"]) == 1:
                    banked_wins[drv] = banked_wins.get(drv, 0) + 1
                if pd.notna(row["Position"]) and int(row["Position"]) <= 3:
                    banked_pods[drv] = banked_pods.get(drv, 0) + 1

    # Ensure season-start mean reversion is applied for target_year even at completed_rounds == 0
    state.start_new_season(target_year)
    return state, banked_pts, banked_wins, banked_pods


def simulate_season_from_checkpoint(
    model: RaceEnsembleModel,
    raw_df: pd.DataFrame,
    target_year: int,
    completed_rounds: int = 0,
    n_sims: int = 6000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulate the remainder of `target_year` strictly using information available
    after `completed_rounds` (0 = pure pre-season forecast).
    """
    season_raw = raw_df[raw_df["Year"] == target_year].copy()
    state, banked_pts, banked_wins, banked_pods = _replay_state_up_to(
        raw_df, target_year, completed_rounds
    )

    # Determine the active roster for target_year using the earliest round's entrants
    # (or latest round up to completed_rounds so mid-season replacements are reflected when known)
    if completed_rounds == 0:
        r1 = season_raw[season_raw["Round"] == season_raw["Round"].min()]
        grid_df = r1[["Driver", "Team"]].drop_duplicates(subset=["Driver"]).reset_index(drop=True)
    else:
        seen = season_raw[season_raw["Round"] <= completed_rounds]
        # Take each driver's most recent team up to completed_rounds, prioritizing drivers active in latest round
        latest_rnd = int(seen["Round"].max())
        active_now = seen[seen["Round"] == latest_rnd][["Driver", "Team"]].drop_duplicates(subset=["Driver"])
        others = seen[~seen["Driver"].isin(active_now["Driver"])][["Driver", "Team"]].drop_duplicates(subset=["Driver"], keep="last")
        grid_df = pd.concat([active_now, others], ignore_index=True)

    # Attach career starts for rookie uncertainty scaling
    grid_df["CareerStarts"] = [state.driver_starts[d] for d in grid_df["Driver"]]

    # Remaining calendar for target_year
    cal = (
        season_raw[season_raw["Round"] > completed_rounds][
            ["Round", "CircuitType", "HasSprint"]
        ]
        .drop_duplicates(subset=["Round"])
        .sort_values("Round")
    )
    total_rounds = int(season_raw["Round"].max())

    # Season-level car uncertainty shrinks as more rounds of target_year are observed
    is_reset = target_year in REGULATION_RESET_YEARS
    base_car_std = 0.56 if is_reset else 0.27
    rem_car_std = base_car_std / np.sqrt(1.0 + 0.55 * completed_rounds)
    rem_drv_std = 0.16 / np.sqrt(1.0 + 0.30 * completed_rounds)

    round_preds = []
    for _, crow in cal.iterrows():
        rnd_num = int(crow["Round"])
        ctype = str(crow["CircuitType"])
        feat_rows = [
            state.snapshot_features(
                driver=g["Driver"],
                team=g["Team"],
                circuit_type=ctype,
                year=target_year,
                round_num=rnd_num,
                total_rounds=total_rounds,
            )
            for _, g in grid_df.iterrows()
        ]
        X_rnd = pd.DataFrame(feat_rows)
        round_preds.append(
            {
                "Round": rnd_num,
                "HasSprint": bool(crow["HasSprint"]),
                "scores": model.predict_race_score(X_rnd),
                "dnf_probs": model.predict_dnf_prob(X_rnd),
            }
        )

    return simulate_season(
        round_predictions=round_preds,
        grid_df=grid_df,
        already_scored_points=banked_pts,
        already_scored_wins=banked_wins,
        already_scored_podiums=banked_pods,
        race_noise_std=model.race_noise_std,
        car_season_std=float(rem_car_std),
        driver_season_std=float(rem_drv_std),
        n_sims=n_sims,
        seed=seed,
    )


def run_walk_forward_validation(
    race_features_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    eval_years: list[int] | None = None,
    n_sims: int = 5000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Strictly leak-free temporal walk-forward validation across seasons.
    For each test year Y, train ONLY on years < Y (excluding 2018 burn-in), then evaluate:
      - Race-level non-DNF score R2, position MAE, Spearman rank correlation, DNF ROC-AUC
      - Full-season championship points MAE & Spearman rho (Pre-season R0 and Mid-season R5)
    """
    years = eval_years or [2021, 2022, 2023, 2024, 2025, 2026]
    fold_records = []
    race_preds_all = []

    for test_yr in years:
        train_df = race_features_df[
            (race_features_df["Year"] >= 2019) & (race_features_df["Year"] < test_yr)
        ].copy()
        test_df = race_features_df[race_features_df["Year"] == test_yr].copy()
        if train_df.empty or test_df.empty:
            continue

        model = fit_race_ensemble(train_df)

        # 1. Race-level evaluation (strictly out-of-time)
        test_df["PredScore"] = model.predict_race_score(test_df)
        test_df["PredDNFProb"] = model.predict_dnf_prob(test_df)
        # Convert predicted race score to implied finishing rank within each round
        test_df["PredRank"] = test_df.groupby("Round")["PredScore"].rank(
            ascending=False, method="first"
        )

        fin = test_df[test_df["TargetIsDNF"] == 0]
        race_r2 = float(r2_score(fin["TargetRaceScore"], fin["PredScore"]))
        race_pos_mae = float(mean_absolute_error(fin["TargetPosition"], fin["PredRank"]))
        race_spearman = float(
            np.mean(
                [
                    spearmanr(g["TargetPosition"], g["PredRank"]).statistic
                    for _, g in fin.groupby("Round")
                    if len(g) >= 5
                ]
            )
        )
        dnf_auc = float(roc_auc_score(test_df["TargetIsDNF"], test_df["PredDNFProb"]))
        race_preds_all.append(test_df)

        # 2. Full-season championship simulation evaluation (Pre-season R0 & After Round 5)
        actual_standings = (
            raw_df[raw_df["Year"] == test_yr]
            .groupby("Driver", as_index=False)["TotalWeekendPoints"]
            .sum()
            .rename(columns={"TotalWeekendPoints": "ActualPoints"})
            .sort_values("ActualPoints", ascending=False)
            .reset_index(drop=True)
        )
        actual_champ = actual_standings.iloc[0]["Driver"]
        actual_top3 = set(actual_standings.head(3)["Driver"])

        pred_r0, _ = simulate_season_from_checkpoint(
            model, raw_df, test_yr, completed_rounds=0, n_sims=n_sims, seed=42 + test_yr
        )
        m0 = actual_standings.merge(pred_r0[["Driver", "ExpectedPoints", "WinProbability"]], on="Driver", how="inner")
        champ_mae_r0 = float(mean_absolute_error(m0["ActualPoints"], m0["ExpectedPoints"]))
        champ_rmse_r0 = float(np.sqrt(mean_squared_error(m0["ActualPoints"], m0["ExpectedPoints"])))
        champ_r2_r0 = float(r2_score(m0["ActualPoints"], m0["ExpectedPoints"]))
        champ_rho_r0 = float(spearmanr(m0["ActualPoints"], m0["ExpectedPoints"]).statistic)
        pred_champ_r0 = pred_r0.iloc[0]["Driver"]
        top3_hits_r0 = len(actual_top3 & set(pred_r0.head(3)["Driver"]))

        pred_r5, _ = simulate_season_from_checkpoint(
            model, raw_df, test_yr, completed_rounds=5, n_sims=n_sims, seed=142 + test_yr
        )
        m5 = actual_standings.merge(pred_r5[["Driver", "ExpectedPoints", "WinProbability"]], on="Driver", how="inner")
        champ_mae_r5 = float(mean_absolute_error(m5["ActualPoints"], m5["ExpectedPoints"]))
        champ_rmse_r5 = float(np.sqrt(mean_squared_error(m5["ActualPoints"], m5["ExpectedPoints"])))
        champ_r2_r5 = float(r2_score(m5["ActualPoints"], m5["ExpectedPoints"]))
        champ_rho_r5 = float(spearmanr(m5["ActualPoints"], m5["ExpectedPoints"]).statistic)
        pred_champ_r5 = pred_r5.iloc[0]["Driver"]
        top3_hits_r5 = len(actual_top3 & set(pred_r5.head(3)["Driver"]))

        fold_records.append(
            {
                "Year": test_yr,
                "IsRegReset": test_yr in REGULATION_RESET_YEARS,
                "RaceScoreR2": round(race_r2, 4),
                "RacePosMAE": round(race_pos_mae, 2),
                "RaceSpearman": round(race_spearman, 4),
                "DNFAuc": round(dnf_auc, 4),
                "PreseasonChampMAE": round(champ_mae_r0, 2),
                "PreseasonChampRMSE": round(champ_rmse_r0, 2),
                "PreseasonChampR2": round(champ_r2_r0, 4),
                "PreseasonSpearman": round(champ_rho_r0, 4),
                "PreseasonPredChamp": pred_champ_r0,
                "PreseasonTop3Hits": top3_hits_r0,
                "Round5ChampMAE": round(champ_mae_r5, 2),
                "Round5ChampRMSE": round(champ_rmse_r5, 2),
                "Round5ChampR2": round(champ_r2_r5, 4),
                "Round5Spearman": round(champ_rho_r5, 4),
                "Round5PredChamp": pred_champ_r5,
                "Round5Top3Hits": top3_hits_r5,
                "ActualChamp": actual_champ,
                "ChampHitR0": int(pred_champ_r0 == actual_champ),
                "ChampHitR5": int(pred_champ_r5 == actual_champ),
            }
        )

    wf_df = pd.DataFrame(fold_records)
    race_eval_df = pd.concat(race_preds_all, ignore_index=True)

    # Compute summary metrics (plus permutation importance on final out-of-time fold 2026)
    stable_df = wf_df[~wf_df["IsRegReset"]]
    summary = {
        "eval_years": f"{wf_df['Year'].min()}-{wf_df['Year'].max()}",
        "race_score_r2": float(wf_df["RaceScoreR2"].mean()),
        "race_pos_mae": float(wf_df["RacePosMAE"].mean()),
        "race_spearman": float(wf_df["RaceSpearman"].mean()),
        "dnf_auc": float(wf_df["DNFAuc"].mean()),
        "preseason_champ_mae": float(wf_df["PreseasonChampMAE"].mean()),
        "preseason_champ_rmse": float(wf_df["PreseasonChampRMSE"].mean()),
        "preseason_champ_r2": float(wf_df["PreseasonChampR2"].mean()),
        "preseason_spearman": float(wf_df["PreseasonSpearman"].mean()),
        "stable_preseason_champ_r2": float(stable_df["PreseasonChampR2"].mean()) if not stable_df.empty else np.nan,
        "stable_preseason_spearman": float(stable_df["PreseasonSpearman"].mean()) if not stable_df.empty else np.nan,
        "round5_champ_mae": float(wf_df["Round5ChampMAE"].mean()),
        "round5_champ_rmse": float(wf_df["Round5ChampRMSE"].mean()),
        "round5_champ_r2": float(wf_df["Round5ChampR2"].mean()),
        "round5_spearman": float(wf_df["Round5Spearman"].mean()),
        "champ_hit_rate_r0": float(wf_df["ChampHitR0"].mean()),
        "champ_hit_rate_r5": float(wf_df["ChampHitR5"].mean()),
    }
    return wf_df, race_eval_df, summary


def run_2026_dynamic_backtest(
    race_features_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    checkpoints: list[int] | None = None,
    n_sims: int = 8000,
) -> pd.DataFrame:
    """
    Strictly out-of-time dynamic backtest of the 2026 season (model trained ONLY on 2019-2025!).
    Tracks how predictions & title odds evolve across the 2026 regulation reset from
    Pre-Season (Round 0) through the final checkered flag.
    """
    train_2019_2025 = race_features_df[
        (race_features_df["Year"] >= 2019) & (race_features_df["Year"] <= 2025)
    ].copy()
    model_pre2026 = fit_race_ensemble(train_2019_2025)

    season_2026 = raw_df[raw_df["Year"] == 2026]
    max_round = int(season_2026["Round"].max())
    actual_2026 = (
        season_2026.groupby("Driver", as_index=False)["TotalWeekendPoints"]
        .sum()
        .rename(columns={"TotalWeekendPoints": "Actual2026Points"})
    )
    actual_rank_map = (
        actual_2026.sort_values("Actual2026Points", ascending=False)
        .reset_index(drop=True)
    )
    actual_rank_map["Actual2026Position"] = actual_rank_map.index + 1

    cps = checkpoints or [0, 1, 2, 3, 5, 8, 12, 16, 20, max_round]
    cps = sorted(set(min(c, max_round) for c in cps))

    all_rows = []
    for cp in cps:
        pred_df, _ = simulate_season_from_checkpoint(
            model_pre2026,
            raw_df,
            target_year=2026,
            completed_rounds=cp,
            n_sims=n_sims,
            seed=2026 + cp,
        )
        merged = pred_df.merge(actual_rank_map, on="Driver", how="left")
        merged["CheckpointRound"] = cp
        merged["CheckpointLabel"] = (
            "Pre-Season (R0)"
            if cp == 0
            else (f"Final (R{cp})" if cp == max_round else f"After R{cp}")
        )
        all_rows.append(merged)

    return pd.concat(all_rows, ignore_index=True)


def compute_permutation_importance(
    race_features_df: pd.DataFrame,
    holdout_year: int = 2026,
) -> pd.DataFrame:
    """Compute leak-free permutation feature importance on a strict temporal holdout year."""
    train_df = race_features_df[
        (race_features_df["Year"] >= 2019) & (race_features_df["Year"] < holdout_year)
    ]
    val_df = race_features_df[
        (race_features_df["Year"] == holdout_year) & (race_features_df["TargetIsDNF"] == 0)
    ]
    model = fit_race_ensemble(train_df)

    X_val = val_df[RACE_FEATURE_COLS].fillna(0.0)
    y_val = val_df["TargetRaceScore"].to_numpy(dtype=float)

    # Wrap ensemble predict in a lightweight sklearn-compatible estimator for permutation_importance
    class _EnsembleWrapper(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            return self

        def predict(self, X):
            return model.predict_race_score(pd.DataFrame(X, columns=RACE_FEATURE_COLS))

    perm = permutation_importance(
        _EnsembleWrapper(),
        X_val,
        y_val,
        scoring="r2",
        n_repeats=20,
        random_state=42,
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": RACE_FEATURE_COLS,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    return imp_df


def save_model(model: RaceEnsembleModel, filepath: Path | str | None = None) -> Path:
    """Persist model as a plain dict bundle so deserialization never depends on __main__."""
    path = Path(filepath or (MODELS_DIR / "race_ensemble_model.pkl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "ridge_model": model.ridge_model,
        "hgb_model": model.hgb_model,
        "dnf_model": model.dnf_model,
        "feature_cols": model.feature_cols,
        "blend_weight_hgb": model.blend_weight_hgb,
        "race_noise_std": model.race_noise_std,
    }
    joblib.dump(bundle, path)
    print(f"Saved race ensemble model to {path}")
    return path


def load_model(filepath: Path | str | None = None) -> RaceEnsembleModel:
    path = Path(filepath or (MODELS_DIR / "race_ensemble_model.pkl"))
    loaded = joblib.load(path)
    if isinstance(loaded, dict):
        return RaceEnsembleModel(**loaded)
    return loaded


def run_training_and_validation() -> tuple[RaceEnsembleModel, pd.DataFrame, dict, pd.DataFrame]:
    """Run full training, walk-forward validation, permutation importance, and 2026 dynamic backtest."""
    race_feat_path = PROCESSED_DIR / "race_features.csv"
    raw_path = PROCESSED_DIR / "race_results_2018_2026.csv"
    if not race_feat_path.exists():
        run_feature_pipeline()

    race_features_df = pd.read_csv(race_feat_path)
    raw_df = pd.read_csv(raw_path)

    print("Running strict walk-forward temporal validation (2021-2026)...")
    wf_df, _, summary = run_walk_forward_validation(race_features_df, raw_df)
    print("\nWalk-Forward Validation by Season:")
    print(
        wf_df[
            [
                "Year",
                "IsRegReset",
                "RacePosMAE",
                "RaceSpearman",
                "PreseasonChampMAE",
                "PreseasonSpearman",
                "Round5ChampMAE",
                "Round5Spearman",
                "Round5PredChamp",
                "ActualChamp",
            ]
        ].to_string(index=False)
    )

    print("\nComputing leak-free permutation feature importance (2026 temporal holdout)...")
    imp_df = compute_permutation_importance(race_features_df, holdout_year=2026)

    print("Running 2026 dynamic in-season backtest (R0 -> R24)...")
    backtest_2026_df = run_2026_dynamic_backtest(race_features_df, raw_df)

    # Fit final production model on all warm seasons (2019-2026) for 2027 forecasting
    full_train = race_features_df[race_features_df["Year"] >= 2019].copy()
    final_model = fit_race_ensemble(full_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    save_model(final_model)
    pd.DataFrame([summary]).to_csv(MODELS_DIR / "model_metrics.csv", index=False)
    imp_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)
    wf_df.to_csv(PREDICTIONS_DIR / "walk_forward_validation.csv", index=False)
    backtest_2026_df.to_csv(PREDICTIONS_DIR / "2026_backtest_evolution.csv", index=False)

    print("\nSaved metrics, feature importance, walk-forward validation, and 2026 backtest evolution.")
    return final_model, wf_df, summary, backtest_2026_df


if __name__ == "__main__":
    run_training_and_validation()
