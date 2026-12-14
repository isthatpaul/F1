"""Dual-Mode Per-Race Grand Prix Predictor (Pre-Weekend & Post-Qualifying) + 10,000-run GP Simulator.

Incorporates:
1. Circuit Engineering DNA (downforce, power sensitivity, tyre degradation, overtaking difficulty,
   typical pit-stop strategy, and strictly-lagged historical track attrition).
2. Current Car Under Current Regulations (era-scoped pace + era-scoped downforce/power/tyre-deg fit).
3. Strategy & Race-Day Conversion (Sunday vs. Saturday car pace delta, pit-wall position gain,
   driver Sunday tyre/racecraft edge, interacted with track tyre degradation).
4. Starting Grid Physics (Post-Qualifying mode: grid lock-in on low-overtaking tracks like Monaco
   vs. recovery-charge potential on passable tracks like Spa/Monza/Interlagos).
5. Weather & Safety-Car Chaos Simulation (Dry / Mixed / Wet + Strategy Volatility).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.ratings import (
    PER_RACE_POST_QUALI_COLS,
    PER_RACE_PRE_WEEKEND_COLS,
    QUALI_FEATURE_COLS,
    RatingState,
    replay_rating_state,
)
from src.utils.config import (
    CALENDAR_2027,
    FORECAST_YEAR,
    GP_POINTS,
    GRID_2027,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    classify_circuit,
    get_circuit_profile,
)

RACE_DNF_COLS = [
    "team_dnf_rate",
    "driver_dnf_rate",
    "driver_excess_dnf_rate",
    "circuit_hist_dnf_rate",
    "circuit_overtaking_diff",
    "is_reg_reset_year",
    "is_pit_lane_start",
]

WEATHER_PROFILES = {
    "Dry": {"noise_mult": 1.00, "dnf_mult": 1.00, "driver_boost": 0.00, "car_damp": 1.00},
    "Mixed": {"noise_mult": 1.24, "dnf_mult": 1.32, "driver_boost": 0.16, "car_damp": 0.90},
    "Wet": {"noise_mult": 1.48, "dnf_mult": 1.65, "driver_boost": 0.34, "car_damp": 0.78},
}

STRATEGY_CHAOS_PROFILES = {
    "Standard": {"noise_mult": 1.00, "strat_mult": 1.00, "dnf_mult": 1.00},
    "Undercut Battle": {"noise_mult": 1.10, "strat_mult": 1.45, "dnf_mult": 1.05},
    "Safety Car Chaos": {"noise_mult": 1.32, "strat_mult": 1.25, "dnf_mult": 1.35},
}


@dataclass
class PerRaceModelBundle:
    """Dual-mode race predictor (Pre-Weekend + Post-Qualifying + Qualifying + DNF)."""

    pre_ridge: Pipeline
    pre_hgb: HistGradientBoostingRegressor
    post_ridge: Pipeline
    post_hgb: HistGradientBoostingRegressor
    quali_ridge: Pipeline
    quali_hgb: HistGradientBoostingRegressor
    dnf_model: Pipeline
    pre_cols: list[str]
    post_cols: list[str]
    quali_cols: list[str]
    dnf_cols: list[str]
    blend_hgb_pre: float = 0.45
    blend_hgb_post: float = 0.40
    pre_noise_std: float = 0.56
    post_noise_std: float = 0.42

    def predict_pre_weekend(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.pre_cols].fillna(0.0)
        return (1.0 - self.blend_hgb_pre) * self.pre_ridge.predict(Xf) + self.blend_hgb_pre * self.pre_hgb.predict(Xf)

    def predict_post_quali(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.post_cols].fillna(0.0)
        return (1.0 - self.blend_hgb_post) * self.post_ridge.predict(Xf) + self.blend_hgb_post * self.post_hgb.predict(Xf)

    def predict_quali_score(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.quali_cols].fillna(0.0)
        return 0.55 * self.quali_ridge.predict(Xf) + 0.45 * self.quali_hgb.predict(Xf)

    def predict_dnf_prob(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.dnf_cols].fillna(0.0)
        return np.clip(self.dnf_model.predict_proba(Xf)[:, 1], 0.02, 0.45)


def _fit_ridge_hgb_pair(
    X: pd.DataFrame,
    y: np.ndarray,
    sample_weight: np.ndarray,
    ridge_alpha: float = 35.0,
    random_state: int = 42,
) -> tuple[Pipeline, HistGradientBoostingRegressor]:
    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=ridge_alpha))])
    ridge.fit(X, y, ridge__sample_weight=sample_weight)

    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.04,
        max_depth=4,
        min_samples_leaf=28,
        l2_regularization=6.0,
        random_state=random_state,
    )
    hgb.fit(X, y, sample_weight=sample_weight)
    return ridge, hgb


def fit_per_race_models(
    train_df: pd.DataFrame,
    random_state: int = 42,
) -> PerRaceModelBundle:
    """Fit Pre-Weekend, Post-Qualifying, Qualifying, and Circuit-Aware DNF models."""
    fin = train_df[train_df["TargetIsDNF"] == 0].copy()
    if len(fin) < 50:
        fin = train_df.copy()

    max_yr = int(fin["Year"].max())
    fin_w = np.power(0.84, max_yr - fin["Year"].to_numpy(dtype=float))
    y_race = fin["TargetRaceScore"].to_numpy(dtype=float)

    # 1. Pre-Weekend Race Pace Ensemble
    X_pre = fin[PER_RACE_PRE_WEEKEND_COLS].fillna(0.0)
    pre_ridge, pre_hgb = _fit_ridge_hgb_pair(X_pre, y_race, fin_w, ridge_alpha=40.0, random_state=random_state)
    pred_pre = 0.55 * pre_ridge.predict(X_pre) + 0.45 * pre_hgb.predict(X_pre)
    pre_noise = float(np.clip(np.std(y_race - pred_pre) * 1.12, 0.44, 0.85))

    # 2. Post-Qualifying / Race-Day Ensemble (with Grid x Overtaking physics)
    X_post = fin[PER_RACE_POST_QUALI_COLS].fillna(0.0)
    post_ridge, post_hgb = _fit_ridge_hgb_pair(X_post, y_race, fin_w, ridge_alpha=30.0, random_state=random_state + 1)
    pred_post = 0.60 * post_ridge.predict(X_post) + 0.40 * post_hgb.predict(X_post)
    post_noise = float(np.clip(np.std(y_race - pred_post) * 1.12, 0.32, 0.70))

    # 3. Qualifying Order Ensemble (trained on all entrants with valid qualifying position)
    all_w = np.power(0.84, max_yr - train_df["Year"].to_numpy(dtype=float))
    X_q = train_df[QUALI_FEATURE_COLS].fillna(0.0)
    y_q = train_df["TargetQualiScore"].to_numpy(dtype=float)
    q_ridge, q_hgb = _fit_ridge_hgb_pair(X_q, y_q, all_w, ridge_alpha=35.0, random_state=random_state + 2)

    # 4. Circuit-Aware DNF Classifier
    X_dnf = train_df[RACE_DNF_COLS].fillna(0.0)
    y_dnf = train_df["TargetIsDNF"].to_numpy(dtype=int)
    dnf_clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=0.45, max_iter=500))])
    dnf_clf.fit(X_dnf, y_dnf)

    return PerRaceModelBundle(
        pre_ridge=pre_ridge,
        pre_hgb=pre_hgb,
        post_ridge=post_ridge,
        post_hgb=post_hgb,
        quali_ridge=q_ridge,
        quali_hgb=q_hgb,
        dnf_model=dnf_clf,
        pre_cols=list(PER_RACE_PRE_WEEKEND_COLS),
        post_cols=list(PER_RACE_POST_QUALI_COLS),
        quali_cols=list(QUALI_FEATURE_COLS),
        dnf_cols=list(RACE_DNF_COLS),
        pre_noise_std=pre_noise,
        post_noise_std=post_noise,
    )


def save_per_race_model(bundle: PerRaceModelBundle, filepath: Path | str | None = None) -> Path:
    path = Path(filepath or (MODELS_DIR / "per_race_model.pkl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "pre_ridge": bundle.pre_ridge,
        "pre_hgb": bundle.pre_hgb,
        "post_ridge": bundle.post_ridge,
        "post_hgb": bundle.post_hgb,
        "quali_ridge": bundle.quali_ridge,
        "quali_hgb": bundle.quali_hgb,
        "dnf_model": bundle.dnf_model,
        "pre_cols": bundle.pre_cols,
        "post_cols": bundle.post_cols,
        "quali_cols": bundle.quali_cols,
        "dnf_cols": bundle.dnf_cols,
        "blend_hgb_pre": bundle.blend_hgb_pre,
        "blend_hgb_post": bundle.blend_hgb_post,
        "pre_noise_std": bundle.pre_noise_std,
        "post_noise_std": bundle.post_noise_std,
    }
    joblib.dump(data, path)
    print(f"Saved per-race dual-mode model bundle to {path}")
    return path


def load_per_race_model(filepath: Path | str | None = None) -> PerRaceModelBundle:
    path = Path(filepath or (MODELS_DIR / "per_race_model.pkl"))
    loaded = joblib.load(path)
    if isinstance(loaded, dict):
        return PerRaceModelBundle(**loaded)
    return loaded


def predict_single_race(
    bundle: PerRaceModelBundle,
    state: RatingState,
    grid_entries: list[dict],
    circuit_id: str,
    year: int,
    round_num: int,
    total_rounds: int = 24,
    mode: str = "pre_weekend",
    custom_grid: dict[str, int] | None = None,
    quali_gaps: dict[str, float] | None = None,
    weather: str = "Dry",
    strategy_chaos: str = "Standard",
    n_sims: int = 10_000,
    seed: int = 2027,
) -> tuple[pd.DataFrame, dict]:
    """
    Predict a single Formula 1 Grand Prix with 10,000 Monte Carlo race simulations.

    Args:
        mode: "pre_weekend" (predicts Saturday grid first, no grid input needed) or
              "post_quali" (uses provided `custom_grid` / real starting grid + overtaking physics).
        weather: "Dry", "Mixed", or "Wet".
        strategy_chaos: "Standard", "Undercut Battle", or "Safety Car Chaos".

    Returns:
        (race_prediction_df, circuit_brief_dict)
    """
    cprof = get_circuit_profile(circuit_id)
    ctype = classify_circuit(circuit_id)
    field_size = len(grid_entries)

    # Step 1: Build pre-weekend features and predict expected Saturday Qualifying order
    pre_rows = []
    for entry in grid_entries:
        drv = entry["Driver"]
        team = entry["Team"]
        snap = state.snapshot_features(
            driver=drv,
            team=team,
            circuit_type=ctype,
            year=year,
            round_num=round_num,
            total_rounds=total_rounds,
            circuit_id=circuit_id,
            field_size=field_size,
        )
        snap["Driver"] = drv
        snap["Team"] = team
        pre_rows.append(snap)
    pre_df = pd.DataFrame(pre_rows)

    pred_q_scores = bundle.predict_quali_score(pre_df)
    pre_df["PredictedQualiPos"] = (
        pd.Series(pred_q_scores).rank(ascending=False, method="first").astype(int).to_numpy()
    )

    # Step 2: Determine active grid (user/actual grid for post_quali, predicted grid for reference)
    if mode == "post_quali" and custom_grid:
        start_grids = [int(custom_grid.get(d, q)) for d, q in zip(pre_df["Driver"], pre_df["PredictedQualiPos"])]
    else:
        start_grids = pre_df["PredictedQualiPos"].tolist()

    # Compute Saturday qualifying z-score & teammate delta when post_quali grid/gaps are known
    if mode == "post_quali":
        q_z_list = []
        if quali_gaps and sum(pd.notna(quali_gaps.get(e["Driver"], np.nan)) for e in grid_entries) >= 6:
            raw_gaps = pd.Series([quali_gaps.get(e["Driver"], np.nan) for e in grid_entries], dtype=float)
            q_neg = -raw_gaps
            q_med = q_neg.median()
            q_mad = (q_neg - q_med).abs().median()
            q_scale = max(q_mad * 1.4826, 0.35)
            q_z_s = ((q_neg - q_med) / q_scale).clip(-2.8, 2.8)
            for idx_e, gpos in enumerate(start_grids):
                v = q_z_s.iloc[idx_e]
                q_z_list.append(
                    float(v)
                    if pd.notna(v)
                    else float(((field_size + 1) / 2.0 - min(gpos, field_size)) / (field_size / 3.2))
                )
        else:
            q_z_list = [
                float(((field_size + 1) / 2.0 - min(gpos, field_size)) / (field_size / 3.2))
                for gpos in start_grids
            ]
        team_q_means: dict[str, list[float]] = {}
        for entry, qz in zip(grid_entries, q_z_list):
            team_q_means.setdefault(entry["Team"], []).append(qz)
        team_q_avg = {t: float(np.mean(vals)) for t, vals in team_q_means.items()}
    else:
        q_z_list = [None] * len(grid_entries)
        team_q_avg = {}

    # Rebuild full feature table with active grid_z / Saturday pace / overtaking physics
    full_rows = []
    for entry, gpos, qz in zip(grid_entries, start_grids, q_z_list):
        drv = entry["Driver"]
        team = entry["Team"]
        qgap = (quali_gaps or {}).get(drv)
        is_pit = gpos > field_size
        q_vs_tm = (
            float(np.clip(2.0 * (qz - team_q_avg[team]), -2.2, 2.2))
            if (qz is not None and team in team_q_avg)
            else None
        )
        snap = state.snapshot_features(
            driver=drv,
            team=team,
            circuit_type=ctype,
            year=year,
            round_num=round_num,
            total_rounds=total_rounds,
            circuit_id=circuit_id,
            grid_pos=min(gpos, field_size),
            quali_gap_to_pole=qgap,
            quali_pace_z_today=qz,
            quali_vs_teammate_today=q_vs_tm,
            is_pit_lane_start=is_pit,
            field_size=field_size,
        )
        snap["Driver"] = drv
        snap["Team"] = team
        snap["StartGrid"] = int(gpos)
        full_rows.append(snap)
    feat_df = pd.DataFrame(full_rows)
    feat_df["PredictedQualiPos"] = pre_df["PredictedQualiPos"].to_numpy()

    # Step 3: Base race pace prediction + weather / strategy scenario calibration
    w_cfg = WEATHER_PROFILES.get(weather, WEATHER_PROFILES["Dry"])
    s_cfg = STRATEGY_CHAOS_PROFILES.get(strategy_chaos, STRATEGY_CHAOS_PROFILES["Standard"])

    if mode == "post_quali":
        base_score = bundle.predict_post_quali(feat_df)
        base_noise = bundle.post_noise_std
    else:
        base_score = bundle.predict_pre_weekend(feat_df)
        base_noise = bundle.pre_noise_std

    # Apply physically calibrated weather & strategy perturbations:
    # - Wet weather dampens pure dry-car gap and amplifies driver skill & racecraft
    # - Undercut Battle amplifies Sunday tyre/strategy edge on high-deg tracks
    strat_term = feat_df["strategy_x_tyre_deg"].to_numpy(dtype=float)
    drv_skill_term = feat_df["driver_skill"].to_numpy(dtype=float) + 0.08 * feat_df["driver_racecraft"].to_numpy(dtype=float)

    adj_score = (
        base_score * w_cfg["car_damp"]
        + w_cfg["driver_boost"] * drv_skill_term
        + (s_cfg["strat_mult"] - 1.0) * 0.35 * strat_term
    )

    eff_noise = base_noise * w_cfg["noise_mult"] * s_cfg["noise_mult"]
    # High-overtaking-difficulty dry tracks have tighter finish variance once grid is locked
    if mode == "post_quali" and weather == "Dry" and strategy_chaos == "Standard":
        eff_noise *= (1.12 - 0.22 * float(cprof["overtaking_diff"]))

    base_dnf = bundle.predict_dnf_prob(feat_df)
    eff_dnf = np.clip(base_dnf * w_cfg["dnf_mult"] * s_cfg["dnf_mult"], 0.02, 0.52)

    # Step 4: 10,000-Run Vectorized Single-Race Monte Carlo Simulation
    rng = np.random.default_rng(seed)
    n_drv = len(feat_df)
    teams = feat_df["Team"].tolist()
    u_teams = sorted(set(teams))
    t2i = {t: i for i, t in enumerate(u_teams)}
    drv_t_idx = np.array([t2i[t] for t in teams], dtype=np.int32)

    # Correlated car weekend setup/tyre-window shock (shared by teammates on this track!)
    car_wknd_std = 0.22 if mode == "pre_weekend" else 0.11
    car_shock = rng.normal(0.0, car_wknd_std, size=(n_sims, len(u_teams)))
    perf = adj_score[None, :] + car_shock[:, drv_t_idx] + rng.normal(0.0, eff_noise, size=(n_sims, n_drv))
    dnf_mask = rng.random((n_sims, n_drv)) < eff_dnf[None, :]
    perf = np.where(dnf_mask, -1e6, perf)

    order = np.argsort(-perf, axis=1)
    # Assign finishing position 1..N per simulation
    sim_pos = np.empty((n_sims, n_drv), dtype=np.float64)
    sim_rows = np.arange(n_sims)[:, None]
    ranks = np.broadcast_to(np.arange(1, n_drv + 1, dtype=np.float64), (n_sims, n_drv))
    sim_pos[sim_rows, order] = ranks

    sim_pts = np.zeros((n_sims, n_drv), dtype=np.float64)
    gp_pts_arr = np.array(GP_POINTS, dtype=np.float64)
    row_idx = np.arange(n_sims)
    for pos_i in range(min(len(gp_pts_arr), n_drv)):
        d_idx = order[:, pos_i]
        valid = ~dnf_mask[row_idx, d_idx]
        sim_pts[row_idx[valid], d_idx[valid]] += gp_pts_arr[pos_i]

    win_prob = ((order[:, 0:1] == np.arange(n_drv)[None, :]) & (~dnf_mask)).mean(axis=0) * 100.0
    podium_mask = (sim_pos <= 3) & (~dnf_mask)
    top10_mask = (sim_pos <= 10) & (~dnf_mask)

    out_rows = []
    for i, r in feat_df.iterrows():
        pos_i = sim_pos[:, i]
        out_rows.append(
            {
                "Driver": r["Driver"],
                "Team": r["Team"],
                "StartGrid": int(r["StartGrid"]),
                "PredictedQualiPos": int(r["PredictedQualiPos"]),
                "ExpectedFinish": float(pos_i.mean()),
                "FinishP10": float(np.percentile(pos_i, 10)),
                "FinishP90": float(np.percentile(pos_i, 90)),
                "WinProb": float(win_prob[i]),
                "PodiumProb": float(podium_mask[:, i].mean() * 100.0),
                "Top10Prob": float(top10_mask[:, i].mean() * 100.0),
                "DNFProb": float(eff_dnf[i] * 100.0),
                "ExpectedPoints": float(sim_pts[:, i].mean()),
                "TrackFitEdge": float(r["team_track_fit"] + 0.5 * r["driver_exact_track_affinity"]),
                "StrategyEdge": float(r["strategy_x_tyre_deg"]),
                "PaceScore": float(adj_score[i]),
            }
        )

    pred_df = (
        pd.DataFrame(out_rows)
        .sort_values(["ExpectedPoints", "WinProb", "ExpectedFinish"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    pred_df["PredictedFinish"] = pred_df.index + 1

    # Circuit & Strategy Engineering Brief
    hist_dnf_pct = float(feat_df["circuit_hist_dnf_rate"].iloc[0] * 100.0)
    stops_str = (
        "1-Stop Track Position"
        if cprof["typical_stops"] <= 1.25
        else ("1–2 Stop Flex" if cprof["typical_stops"] <= 1.75 else "2-Stop Undercut / High Deg")
    )
    ovt_str = (
        "Very Hard (Grid Dominant)"
        if cprof["overtaking_diff"] >= 0.80
        else ("Moderate" if cprof["overtaking_diff"] >= 0.48 else "High Overtaking (Pace Dominant)")
    )
    brief = {
        "circuit_id": circuit_id,
        "circuit_label": cprof["label"],
        "downforce": cprof["downforce"],
        "power": cprof["power"],
        "tyre_deg": cprof["tyre_deg"],
        "overtaking_diff": cprof["overtaking_diff"],
        "overtaking_label": ovt_str,
        "typical_stops": cprof["typical_stops"],
        "strategy_label": stops_str,
        "hist_dnf_pct": round(hist_dnf_pct, 1),
        "mode": mode,
        "weather": weather,
        "strategy_chaos": strategy_chaos,
    }
    return pred_df, brief


def run_per_race_walk_forward_backtest(
    race_features_df: pd.DataFrame,
    eval_years: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strictly out-of-time walk-forward evaluation across every Grand Prix (2021-2026)
    comparing Pre-Weekend vs. Post-Qualifying per-race prediction accuracy.
    """
    years = eval_years or [2021, 2022, 2023, 2024, 2025, 2026]
    per_gp_records = []

    for test_yr in years:
        train_df = race_features_df[
            (race_features_df["Year"] >= 2019) & (race_features_df["Year"] < test_yr)
        ].copy()
        test_df = race_features_df[race_features_df["Year"] == test_yr].copy()
        if train_df.empty or test_df.empty:
            continue

        bundle = fit_per_race_models(train_df)
        test_df["PredPreScore"] = bundle.predict_pre_weekend(test_df)
        test_df["PredPostScore"] = bundle.predict_post_quali(test_df)
        test_df["PredQualiScore"] = bundle.predict_quali_score(test_df)

        for rnd, g in test_df.groupby("Round", sort=True):
            g = g.copy()
            g["RankPre"] = g["PredPreScore"].rank(ascending=False, method="first")
            g["RankPost"] = g["PredPostScore"].rank(ascending=False, method="first")
            g["RankQuali"] = g["PredQualiScore"].rank(ascending=False, method="first")

            fin = g[g["TargetIsDNF"] == 0]
            actual_sorted = g.sort_values("TargetPosition")
            actual_winner = actual_sorted.iloc[0]["Driver"]
            actual_podium = set(actual_sorted.head(3)["Driver"])
            actual_top10 = set(actual_sorted.head(10)["Driver"])

            pre_sorted = g.sort_values("RankPre")
            post_sorted = g.sort_values("RankPost")

            per_gp_records.append(
                {
                    "Year": int(test_yr),
                    "Round": int(rnd),
                    "Race": str(g["Race"].iloc[0]),
                    "CircuitId": str(g["CircuitId"].iloc[0]),
                    "ActualWinner": actual_winner,
                    "PrePredWinner": pre_sorted.iloc[0]["Driver"],
                    "PostPredWinner": post_sorted.iloc[0]["Driver"],
                    "PreWinnerHit": int(pre_sorted.iloc[0]["Driver"] == actual_winner),
                    "PostWinnerHit": int(post_sorted.iloc[0]["Driver"] == actual_winner),
                    "PreWinnerInTop3": int(actual_winner in set(pre_sorted.head(3)["Driver"])),
                    "PostWinnerInTop3": int(actual_winner in set(post_sorted.head(3)["Driver"])),
                    "PrePodiumOverlap": len(actual_podium & set(pre_sorted.head(3)["Driver"])),
                    "PostPodiumOverlap": len(actual_podium & set(post_sorted.head(3)["Driver"])),
                    "PreTop10Overlap": len(actual_top10 & set(pre_sorted.head(10)["Driver"])),
                    "PostTop10Overlap": len(actual_top10 & set(post_sorted.head(10)["Driver"])),
                    "PrePosMAE": round(float(mean_absolute_error(fin["TargetPosition"], fin["RankPre"])), 2),
                    "PostPosMAE": round(float(mean_absolute_error(fin["TargetPosition"], fin["RankPost"])), 2),
                    "PreSpearman": round(float(spearmanr(fin["TargetPosition"], fin["RankPre"]).statistic), 4),
                    "PostSpearman": round(float(spearmanr(fin["TargetPosition"], fin["RankPost"]).statistic), 4),
                    "QualiPosMAE": round(float(mean_absolute_error(g["QualiPosition"], g["RankQuali"])), 2),
                }
            )

    gp_df = pd.DataFrame(per_gp_records)
    summary_df = pd.DataFrame(
        [
            {
                "Mode": "Pre-Weekend (Before Qualifying)",
                "RacesEvaluated": len(gp_df),
                "PosMAE": round(float(gp_df["PrePosMAE"].mean()), 2),
                "SpearmanRho": round(float(gp_df["PreSpearman"].mean()), 4),
                "WinnerHitPct": round(float(gp_df["PreWinnerHit"].mean() * 100.0), 1),
                "WinnerInTop3Pct": round(float(gp_df["PreWinnerInTop3"].mean() * 100.0), 1),
                "AvgPodiumHits": round(float(gp_df["PrePodiumOverlap"].mean()), 2),
                "Top10AccuracyPct": round(float(gp_df["PreTop10Overlap"].mean() * 10.0), 1),
            },
            {
                "Mode": "Post-Qualifying (Grid Locked)",
                "RacesEvaluated": len(gp_df),
                "PosMAE": round(float(gp_df["PostPosMAE"].mean()), 2),
                "SpearmanRho": round(float(gp_df["PostSpearman"].mean()), 4),
                "WinnerHitPct": round(float(gp_df["PostWinnerHit"].mean() * 100.0), 1),
                "WinnerInTop3Pct": round(float(gp_df["PostWinnerInTop3"].mean() * 100.0), 1),
                "AvgPodiumHits": round(float(gp_df["PostPodiumOverlap"].mean()), 2),
                "Top10AccuracyPct": round(float(gp_df["PostTop10Overlap"].mean() * 10.0), 1),
            },
        ]
    )
    return gp_df, summary_df


def replay_state_before_race(
    raw_df: pd.DataFrame, target_year: int, target_round: int
) -> RatingState:
    """Reconstruct leak-free RatingState strictly BEFORE (target_year, target_round)."""
    df = raw_df.sort_values(["Year", "Round", "Position"], na_position="last")
    state = RatingState()
    for (yr, rnd), race_df in df.groupby(["Year", "Round"], sort=True):
        yr_i, rnd_i = int(yr), int(rnd)
        if yr_i > target_year or (yr_i == target_year and rnd_i >= target_round):
            break
        state.start_new_season(yr_i)
        state.update_after_race(race_df)
    state.start_new_season(target_year)
    return state


def run_per_race_training_pipeline() -> tuple[PerRaceModelBundle, pd.DataFrame, pd.DataFrame]:
    """Train production per-race model bundle (2019-2026) and save 2021-2026 GP backtests."""
    race_features_df = pd.read_csv(PROCESSED_DIR / "race_features.csv")

    print("Running strict out-of-time Per-Race Walk-Forward Backtest (2021-2026)...")
    gp_df, summary_df = run_per_race_walk_forward_backtest(race_features_df)
    print("\nPer-Race Backtest Summary (All 2021-2026 Grands Prix):")
    print(summary_df.to_string(index=False))

    # Fit production bundle on all warm seasons (2019-2026) for 2027 race predictions
    prod_train = race_features_df[race_features_df["Year"] >= 2019].copy()
    bundle = fit_per_race_models(prod_train)
    save_per_race_model(bundle)

    # Save out-of-time GP backtests (full 2021-2026 summary + 2026 race-by-race log)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(PREDICTIONS_DIR / "per_race_backtest_summary.csv", index=False)
    gp_df.to_csv(PREDICTIONS_DIR / "per_race_backtest_2021_2026.csv", index=False)

    # Also generate a baseline 2027 Round 1 (Bahrain GP) preview CSV
    raw_df = pd.read_csv(PROCESSED_DIR / "race_results_2018_2026.csv")
    state_2027 = replay_rating_state(raw_df)
    state_2027.start_new_season(FORECAST_YEAR)
    r1 = CALENDAR_2027[0]
    r1_pred, r1_brief = predict_single_race(
        bundle=bundle,
        state=state_2027,
        grid_entries=GRID_2027,
        circuit_id=r1["CircuitId"],
        year=FORECAST_YEAR,
        round_num=r1["Round"],
        mode="pre_weekend",
        n_sims=10_000,
    )
    r1_pred.to_csv(PREDICTIONS_DIR / "2027_r01_bahrain_preview.csv", index=False)
    print(f"\n2027 Round 1 ({r1['Race']} — {r1_brief['circuit_label']}) Top 5 Preview:")
    print(
        r1_pred[["PredictedFinish", "Driver", "Team", "PredictedQualiPos", "WinProb", "PodiumProb", "ExpectedPoints"]]
        .head(5)
        .to_string(index=False)
    )
    return bundle, gp_df, summary_df


if __name__ == "__main__":
    run_per_race_training_pipeline()
