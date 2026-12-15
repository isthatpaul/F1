"""Week 1 Day-0 Benchmark Runner: v2.0 Models vs. Naive Baselines (2021-2026).

Once your `src/evaluation/metrics.py` and `src/evaluation/baselines.py` pass all TDD tests:

    python -m unittest tests/test_week1_evaluation.py -v

run this script to generate your official Day-0 benchmark table:

    python src/evaluation/run_week1_benchmark.py

Then record the printed table and your analysis in `docs/EXPERIMENTS.md` as Experiment 000.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from src.models.race_predictor import fit_per_race_models
from src.utils.config import PREDICTIONS_DIR, PROCESSED_DIR


def simulate_race_distributions(
    scores: np.ndarray,
    dnf_probs: np.ndarray,
    teams: list[str],
    noise_std: float,
    car_wknd_std: float = 0.18,
    n_sims: int = 3000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Helper (already implemented): convert 1-race pace scores into simulated probability distributions.

    Uses the same vectorized Monte Carlo draw mechanics as `src/models/race_predictor.py` so every
    baseline and v2.0 model is evaluated on an apples-to-apples probabilistic footing.

    Returns dict with:
        - "win_prob": shape (N,), probability each entrant wins (sums to ~1.0)
        - "podium_prob": shape (N,), probability each entrant finishes top 3 (and doesn't DNF)
        - "top10_prob": shape (N,), probability each entrant finishes top 10 (and doesn't DNF)
        - "finish_prob_matrix": shape (N, N), row i col j = P(entrant i finishes P{j+1})
        - "finish_p10": shape (N,), 10th percentile simulated finish position
        - "finish_p90": shape (N,), 90th percentile simulated finish position
    """
    rng = np.random.default_rng(seed)
    n_drv = len(scores)
    u_teams = sorted(set(teams))
    t2i = {t: i for i, t in enumerate(u_teams)}
    drv_t_idx = np.array([t2i[t] for t in teams], dtype=np.int32)

    car_shock = rng.normal(0.0, car_wknd_std, size=(n_sims, len(u_teams)))
    perf = scores[None, :] + car_shock[:, drv_t_idx] + rng.normal(0.0, noise_std, size=(n_sims, n_drv))
    dnf_mask = rng.random((n_sims, n_drv)) < np.clip(dnf_probs, 0.01, 0.50)[None, :]
    perf = np.where(dnf_mask, -1e6, perf)

    order = np.argsort(-perf, axis=1)
    sim_pos = np.empty((n_sims, n_drv), dtype=np.int32)
    sim_rows = np.arange(n_sims)[:, None]
    ranks = np.broadcast_to(np.arange(1, n_drv + 1, dtype=np.int32), (n_sims, n_drv))
    sim_pos[sim_rows, order] = ranks

    # Full N x N finish position probability matrix: finish_prob_matrix[driver_i, pos_j]
    finish_counts = np.zeros((n_drv, n_drv), dtype=np.float64)
    for pos_idx in range(n_drv):
        counts = np.bincount(order[:, pos_idx], minlength=n_drv)
        finish_counts[:, pos_idx] = counts
    finish_prob_matrix = finish_counts / float(n_sims)

    win_prob = ((order[:, 0:1] == np.arange(n_drv)[None, :]) & (~dnf_mask)).mean(axis=0)
    podium_prob = ((sim_pos <= 3) & (~dnf_mask)).mean(axis=0)
    top10_prob = ((sim_pos <= 10) & (~dnf_mask)).mean(axis=0)

    return {
        "win_prob": win_prob,
        "podium_prob": podium_prob,
        "top10_prob": top10_prob,
        "finish_prob_matrix": finish_prob_matrix,
        "finish_p10": np.percentile(sim_pos, 10, axis=0),
        "finish_p90": np.percentile(sim_pos, 90, axis=0),
    }


def evaluate_score_column(
    eval_df: pd.DataFrame,
    score_col: str,
    dnf_col: str | None,
    noise_std: float,
    car_wknd_std: float,
    n_sims: int = 3000,
) -> dict[str, float]:
    """Aggregate point + probabilistic metrics across all races in `eval_df` using `metrics.py`."""
    pos_maes: list[float] = []
    spearmans: list[float] = []
    winner_hits: list[int] = []

    winner_indices: list[int] = []
    winner_prob_dists: list[np.ndarray] = []

    win_y_all: list[int] = []
    win_p_all: list[float] = []
    pod_y_all: list[int] = []
    pod_p_all: list[float] = []
    top10_y_all: list[int] = []
    top10_p_all: list[float] = []

    actual_positions_all: list[int] = []
    finish_prob_dists_all: list[np.ndarray] = []
    p10_all: list[float] = []
    p90_all: list[float] = []

    for (yr, rnd), g in eval_df.groupby(["Year", "Round"], sort=True):
        g = g.reset_index(drop=True)
        scores = g[score_col].to_numpy(dtype=float)
        if dnf_col and dnf_col in g.columns:
            dnf_probs = g[dnf_col].to_numpy(dtype=float)
        else:
            dnf_probs = np.full(len(g), 0.13, dtype=float)  # historical F1 average DNF rate

        sim = simulate_race_distributions(
            scores=scores,
            dnf_probs=dnf_probs,
            teams=g["Team"].tolist(),
            noise_std=noise_std,
            car_wknd_std=car_wknd_std,
            n_sims=n_sims,
            seed=int(yr) * 100 + int(rnd),
        )

        # Deterministic point-rank evaluation (matching v2.0 conventions)
        pred_rank = pd.Series(scores).rank(ascending=False, method="first").to_numpy()
        fin_mask = g["TargetIsDNF"].to_numpy() == 0
        pos_maes.append(float(mean_absolute_error(g.loc[fin_mask, "TargetPosition"], pred_rank[fin_mask])))
        spearmans.append(float(spearmanr(g.loc[fin_mask, "TargetPosition"], pred_rank[fin_mask]).statistic))

        actual_pos = g["TargetPosition"].to_numpy(dtype=int)
        winner_idx = int(np.argmin(actual_pos))
        pred_winner_idx = int(np.argmax(scores))
        winner_hits.append(int(pred_winner_idx == winner_idx))

        # Collect probabilistic targets & predictions
        winner_indices.append(winner_idx)
        winner_prob_dists.append(sim["win_prob"])

        is_win = (actual_pos == 1).astype(int)
        is_pod = ((actual_pos <= 3) & fin_mask).astype(int)
        is_top10 = ((actual_pos <= 10) & fin_mask).astype(int)

        win_y_all.extend(is_win.tolist())
        win_p_all.extend(sim["win_prob"].tolist())
        pod_y_all.extend(is_pod.tolist())
        pod_p_all.extend(sim["podium_prob"].tolist())
        top10_y_all.extend(is_top10.tolist())
        top10_p_all.extend(sim["top10_prob"].tolist())

        actual_positions_all.extend(actual_pos.tolist())
        finish_prob_dists_all.extend(sim["finish_prob_matrix"])
        p10_all.extend(sim["finish_p10"].tolist())
        p90_all.extend(sim["finish_p90"].tolist())

    # Compute proper scoring & coverage metrics via your implementations in metrics.py
    cov = interval_coverage(actual_positions_all, p10_all, p90_all)
    return {
        "Races": len(pos_maes),
        "PosMAE": round(float(np.mean(pos_maes)), 3),
        "Spearman": round(float(np.mean(spearmans)), 4),
        "WinnerHitPct": round(float(np.mean(winner_hits) * 100.0), 1),
        "WinnerLogLoss": round(multiclass_log_loss(winner_indices, winner_prob_dists), 4),
        "WinBrier": round(binary_brier_score(win_y_all, win_p_all), 5),
        "PodiumBrier": round(binary_brier_score(pod_y_all, pod_p_all), 5),
        "Top10Brier": round(binary_brier_score(top10_y_all, top10_p_all), 5),
        "FinishRPS": round(ranked_probability_score(actual_positions_all, finish_prob_dists_all), 5),
        "P10_P90_Cov": round(cov["coverage"] * 100.0, 1),
        "P10_P90_Width": round(cov["mean_width"], 2),
    }


def run_benchmark(eval_years: list[int] | None = None, n_sims: int = 3000) -> pd.DataFrame:
    """Run strict walk-forward benchmark comparing 3 naive baselines vs. v2.0 models (2021-2026)."""
    years = eval_years or [2021, 2022, 2023, 2024, 2025, 2026]
    race_features_df = pd.read_csv(PROCESSED_DIR / "race_features.csv")
    race_results_df = pd.read_csv(PROCESSED_DIR / "race_results_2018_2026.csv")

    # 1. Attach Baseline 2 (strictly lagged rolling finish score) across all seasons
    rolling_df = predict_rolling_finish_baseline(race_results_df, window=5)
    df = race_features_df.merge(rolling_df, on=["Year", "Round", "Driver"], how="left")
    df["BaselineRolling5"] = df["BaselineScore"].fillna(0.0)

    # 2. Attach Baseline 3 (pure constructor pace)
    df["BaselinePureCar"] = predict_pure_car_pace_baseline(df)

    # 3. Attach Baseline 1 (post-qualifying grid order) race-by-race
    grid_scores = np.zeros(len(df), dtype=float)
    for _, idx in df.groupby(["Year", "Round"]).groups.items():
        grid_scores[idx] = predict_grid_order_baseline(df.loc[idx])
    df["BaselineGridOrder"] = grid_scores

    # 4. Walk-forward v2.0 Pre-Weekend & Post-Qualifying out-of-time predictions
    fold_frames = []
    pre_noises, post_noises = [], []
    for test_yr in years:
        train_df = df[(df["Year"] >= 2019) & (df["Year"] < test_yr)].copy()
        test_df = df[df["Year"] == test_yr].copy()
        if train_df.empty or test_df.empty:
            continue
        bundle = fit_per_race_models(train_df)
        test_df["V2PreWeekend"] = bundle.predict_pre_weekend(test_df)
        test_df["V2PostQuali"] = bundle.predict_post_quali(test_df)
        test_df["V2DNFProb"] = bundle.predict_dnf_prob(test_df)
        pre_noises.append(bundle.pre_noise_std)
        post_noises.append(bundle.post_noise_std)
        fold_frames.append(test_df)

    eval_all = pd.concat(fold_frames, ignore_index=True)
    mean_pre_noise = float(np.mean(pre_noises))
    mean_post_noise = float(np.mean(post_noises))

    # Compare all 5 systems on the exact same 137 holdout Grands Prix
    systems = [
        ("Baseline: Rolling-5 Finish (Pre)", "BaselineRolling5", None, mean_pre_noise, 0.22),
        ("Baseline: Pure Car Pace (Pre)", "BaselinePureCar", None, mean_pre_noise, 0.22),
        ("v2.0 Model: Pre-Weekend", "V2PreWeekend", "V2DNFProb", mean_pre_noise, 0.22),
        ("Baseline: Grid Order (Post-Q)", "BaselineGridOrder", None, mean_post_noise, 0.11),
        ("v2.0 Model: Post-Qualifying", "V2PostQuali", "V2DNFProb", mean_post_noise, 0.11),
    ]

    rows = []
    for label, col, dnf_col, noise_std, car_std in systems:
        res = evaluate_score_column(
            eval_all,
            score_col=col,
            dnf_col=dnf_col,
            noise_std=noise_std,
            car_wknd_std=car_std,
            n_sims=n_sims,
        )
        rows.append({"Model": label, **res})

    summary_df = pd.DataFrame(rows)

    # Bonus diagnostic: check P10-P90 coverage on the 2026 season backtest CSV (Checkpoint R0 & R5)
    bt_path = PREDICTIONS_DIR / "2026_backtest_evolution.csv"
    if bt_path.exists():
        bt = pd.read_csv(bt_path)
        print("\n--- 2026 Season Championship Points Interval Coverage (Nominal 80%: P10-P90) ---")
        for cp in [0, 5, 12]:
            sub = bt[bt["CheckpointRound"] == cp].dropna(subset=["Actual2026Points"])
            if not sub.empty:
                cov_s = interval_coverage(sub["Actual2026Points"], sub["PointsP10"], sub["PointsP90"])
                print(
                    f"  Checkpoint R{cp:02d}: coverage={cov_s['coverage']*100:.1f}% "
                    f"(below={cov_s['below_rate']*100:.1f}%, above={cov_s['above_rate']*100:.1f}%, "
                    f"mean_width={cov_s['mean_width']:.1f} pts)"
                )

    print("\n--- Week 1 Day-0 Benchmark (2021-2026, 137 Holdout Grands Prix) ---\n")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    run_benchmark()
