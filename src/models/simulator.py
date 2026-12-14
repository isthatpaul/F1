"""Vectorized 10,000-run Monte Carlo F1 Championship Simulator.

Simulates Grand Prix and Sprint weekends using:
- Correlated season-level constructor pace uncertainty (shared by teammates)
- Driver-level season form uncertainty (wider for rookies / team switches)
- Calibrated race-weekend variance (from out-of-sample ML residuals)
- Calibrated per-driver mechanical + incident DNF probabilities
- Exact F1 Grand Prix (25-18-15-...) and Sprint (8-7-6-...) points systems
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import GP_POINTS, SPRINT_POINTS


def simulate_season(
    round_predictions: list[dict],
    grid_df: pd.DataFrame,
    already_scored_points: dict[str, float] | None = None,
    already_scored_wins: dict[str, int] | None = None,
    already_scored_podiums: dict[str, int] | None = None,
    race_noise_std: float = 0.62,
    car_season_std: float = 0.26,
    driver_season_std: float = 0.14,
    n_sims: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run vectorized Monte Carlo simulations over all remaining rounds of a season.

    Args:
        round_predictions: List of dicts, one per remaining round:
            {
                "Round": int,
                "HasSprint": bool,
                "scores": np.ndarray shape (n_drivers,) — predicted race score (higher=better),
                "dnf_probs": np.ndarray shape (n_drivers,) — per-race DNF probability in [0, 1],
            }
        grid_df: DataFrame with columns ["Driver", "Team"] (optionally "IsRookie", "PrevYearPoints")
            aligned in the exact order of `scores` and `dnf_probs`.
        already_scored_points: Actual points already banked earlier in the season (for mid-season mode).
        already_scored_wins: Actual wins already banked earlier in the season.
        already_scored_podiums: Actual podiums already banked earlier in the season.
        race_noise_std: Out-of-sample race-to-race score residual std.
        car_season_std: Correlated season-long constructor pace uncertainty.
        driver_season_std: Season-long driver form uncertainty.
        n_sims: Number of Monte Carlo seasons to simulate.
        seed: Random seed for reproducibility.

    Returns:
        (driver_predictions_df, constructor_predictions_df)
    """
    rng = np.random.default_rng(seed)
    drivers = grid_df["Driver"].tolist()
    teams = grid_df["Team"].tolist()
    n_drivers = len(drivers)

    unique_teams = sorted(set(teams))
    team_to_idx = {t: i for i, t in enumerate(unique_teams)}
    driver_team_idx = np.array([team_to_idx[t] for t in teams], dtype=np.int32)
    n_teams = len(unique_teams)

    # Rookie / newcomer drivers get slightly higher season-level uncertainty
    if "CareerStarts" in grid_df.columns:
        starts = grid_df["CareerStarts"].fillna(0).to_numpy(dtype=float)
        drv_std_vec = np.where(starts < 10, driver_season_std * 1.65, driver_season_std)
    else:
        drv_std_vec = np.full(n_drivers, driver_season_std, dtype=float)

    # Initialize banked points/wins/podiums
    base_pts = np.array(
        [(already_scored_points or {}).get(d, 0.0) for d in drivers], dtype=np.float64
    )
    base_wins = np.array(
        [(already_scored_wins or {}).get(d, 0) for d in drivers], dtype=np.float64
    )
    base_pods = np.array(
        [(already_scored_podiums or {}).get(d, 0) for d in drivers], dtype=np.float64
    )

    sim_points = np.broadcast_to(base_pts, (n_sims, n_drivers)).copy()
    sim_wins = np.broadcast_to(base_wins, (n_sims, n_drivers)).copy()
    sim_podiums = np.broadcast_to(base_pods, (n_sims, n_drivers)).copy()

    # Persistent season-level correlated constructor shock + individual driver shock
    car_shocks = rng.normal(0.0, car_season_std, size=(n_sims, n_teams))
    drv_shocks = rng.normal(0.0, 1.0, size=(n_sims, n_drivers)) * drv_std_vec[None, :]
    persistent_shift = car_shocks[:, driver_team_idx] + drv_shocks

    sim_rows = np.arange(n_sims)
    gp_pts_arr = np.array(GP_POINTS, dtype=np.float64)
    sprint_pts_arr = np.array(SPRINT_POINTS, dtype=np.float64)

    for rnd in round_predictions:
        scores = np.asarray(rnd["scores"], dtype=np.float64)
        dnf_probs = np.clip(np.asarray(rnd["dnf_probs"], dtype=np.float64), 0.01, 0.45)

        # --- Grand Prix simulation ---
        gp_perf = scores[None, :] + persistent_shift + rng.normal(0.0, race_noise_std, size=(n_sims, n_drivers))
        gp_dnf = rng.random((n_sims, n_drivers)) < dnf_probs[None, :]
        gp_perf = np.where(gp_dnf, -1e6, gp_perf)

        gp_order = np.argsort(-gp_perf, axis=1)
        max_pts_pos = min(len(gp_pts_arr), n_drivers)
        for pos in range(max_pts_pos):
            d_idx = gp_order[:, pos]
            valid = ~gp_dnf[sim_rows, d_idx]
            sim_points[sim_rows[valid], d_idx[valid]] += gp_pts_arr[pos]
            if pos == 0:
                sim_wins[sim_rows[valid], d_idx[valid]] += 1.0
            if pos < 3:
                sim_podiums[sim_rows[valid], d_idx[valid]] += 1.0

        # --- Sprint race simulation (~1/3 race distance -> lower DNF & slightly tighter variance) ---
        if rnd.get("HasSprint", False):
            sp_perf = scores[None, :] + persistent_shift + rng.normal(0.0, race_noise_std * 0.85, size=(n_sims, n_drivers))
            sp_dnf = rng.random((n_sims, n_drivers)) < (dnf_probs[None, :] * 0.45)
            sp_perf = np.where(sp_dnf, -1e6, sp_perf)

            sp_order = np.argsort(-sp_perf, axis=1)
            max_sp_pos = min(len(sprint_pts_arr), n_drivers)
            for pos in range(max_sp_pos):
                d_idx = sp_order[:, pos]
                valid = ~sp_dnf[sim_rows, d_idx]
                sim_points[sim_rows[valid], d_idx[valid]] += sprint_pts_arr[pos]

    # Drivers' Championship rankings per simulation (tie-break by GP wins, then podiums)
    tiebreak_score = sim_points + 1e-4 * sim_wins + 1e-7 * sim_podiums
    final_order = np.argsort(-tiebreak_score, axis=1)
    champ_winners = final_order[:, 0]
    top3_mask = np.zeros((n_sims, n_drivers), dtype=bool)
    for k in range(min(3, n_drivers)):
        top3_mask[sim_rows, final_order[:, k]] = True

    win_prob = np.bincount(champ_winners, minlength=n_drivers) / n_sims * 100.0
    top3_prob = top3_mask.mean(axis=0) * 100.0

    # Aggregate driver stats
    drv_records = []
    for i, (drv, team) in enumerate(zip(drivers, teams)):
        pts_i = sim_points[:, i]
        rec = {
            "Driver": drv,
            "Team": team,
            "ExpectedPoints": float(pts_i.mean()),
            "PointsP10": float(np.percentile(pts_i, 10)),
            "PointsP50": float(np.percentile(pts_i, 50)),
            "PointsP90": float(np.percentile(pts_i, 90)),
            "PointsStd": float(pts_i.std()),
            "WinProbability": float(win_prob[i]),
            "Top3Probability": float(top3_prob[i]),
            "ExpectedWins": float(sim_wins[:, i].mean()),
            "ExpectedPodiums": float(sim_podiums[:, i].mean()),
        }
        if "PrevYearPoints" in grid_df.columns:
            rec["PrevYearPoints"] = float(grid_df.iloc[i]["PrevYearPoints"])
        if "DriverSkill" in grid_df.columns:
            rec["DriverSkill"] = float(grid_df.iloc[i]["DriverSkill"])
        if "TeamPace" in grid_df.columns:
            rec["TeamPace"] = float(grid_df.iloc[i]["TeamPace"])
        drv_records.append(rec)

    driver_pred_df = (
        pd.DataFrame(drv_records)
        .sort_values(["ExpectedPoints", "WinProbability"], ascending=[False, False])
        .reset_index(drop=True)
    )
    driver_pred_df["PredictedPosition"] = driver_pred_df.index + 1

    # Constructors' Championship aggregation across all simulations
    team_sim_pts = np.zeros((n_sims, n_teams), dtype=np.float64)
    team_sim_wins = np.zeros((n_sims, n_teams), dtype=np.float64)
    for d_i, t_i in enumerate(driver_team_idx):
        team_sim_pts[:, t_i] += sim_points[:, d_i]
        team_sim_wins[:, t_i] += sim_wins[:, d_i]

    team_order = np.argsort(-(team_sim_pts + 1e-4 * team_sim_wins), axis=1)
    team_champ_prob = np.bincount(team_order[:, 0], minlength=n_teams) / n_sims * 100.0

    cons_records = []
    for t_i, team in enumerate(unique_teams):
        tpts = team_sim_pts[:, t_i]
        cons_records.append(
            {
                "Team": team,
                "ExpectedPoints": float(tpts.mean()),
                "PointsP10": float(np.percentile(tpts, 10)),
                "PointsP50": float(np.percentile(tpts, 50)),
                "PointsP90": float(np.percentile(tpts, 90)),
                "WinProbability": float(team_champ_prob[t_i]),
                "ExpectedWins": float(team_sim_wins[:, t_i].mean()),
            }
        )

    constructor_pred_df = (
        pd.DataFrame(cons_records)
        .sort_values(["ExpectedPoints", "WinProbability"], ascending=[False, False])
        .reset_index(drop=True)
    )
    constructor_pred_df["PredictedPosition"] = constructor_pred_df.index + 1

    return driver_pred_df, constructor_pred_df
