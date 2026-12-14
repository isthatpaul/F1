"""Chronological, leak-free Dual Rating Engine separating Driver Skill from Constructor Pace.

Uses a coupled Bayesian state-space / Teammate-Elo update:
  Performance(driver, team, race) ~= CarPace(team) + beta * DriverSkill(driver)

Every feature emitted for race (Year, Round) is computed strictly from races
prior to (Year, Round). Ratings update only *after* each race weekend finishes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.config import REGULATION_RESET_YEARS

# Feature columns strictly available BEFORE race start (zero target leakage)
RACE_FEATURE_COLS = [
    "team_quali_pace",
    "team_race_pace",
    "team_pace_trend",
    "team_dnf_rate",
    "team_recent_pts_per_car",
    "team_circuit_affinity",
    "driver_skill",
    "driver_quali_skill",
    "driver_race_skill",
    "driver_form_ewma",
    "driver_racecraft",
    "driver_dnf_rate",
    "driver_excess_dnf_rate",
    "driver_circuit_affinity",
    "driver_experience",
    "races_with_team",
    "combined_pace_prior",
    "is_reg_reset_year",
    "round_progress",
]

DRIVER_WEIGHT_IN_PACE = 0.35


@dataclass
class RatingState:
    """Mutable chronological state of constructor and driver ratings."""

    # Constructor ratings (zero-centered standardized pace; higher = faster)
    team_quali_pace: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_race_pace: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_pace_short: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_pace_long: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_recent_pts: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 4.5))
    team_dnf_num: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 2.6))
    team_dnf_den: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 20.0))
    team_circuit_pace: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    team_races_in_season: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Driver ratings (zero-centered teammate-adjusted skill; higher = stronger)
    driver_skill: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_quali_skill: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_race_skill: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_form: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_racecraft: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_dnf_num: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 2.6))
    driver_dnf_den: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 20.0))
    driver_circuit_skill: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    driver_starts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    driver_team_stint: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    driver_last_team: dict[str, str] = field(default_factory=dict)

    current_year: int | None = None

    def start_new_season(self, year: int) -> None:
        """Apply inter-season mean reversion (stronger during major regulation resets)."""
        if self.current_year is not None and year != self.current_year:
            is_reset = year in REGULATION_RESET_YEARS
            # Car pace retains ~82% across stable regs, only ~35% across a major reg reset
            car_retain = 0.35 if is_reset else 0.82
            trend_retain = 0.15 if is_reset else 0.45
            rel_decay = 0.50 if is_reset else 0.78

            for t in list(self.team_quali_pace.keys()):
                self.team_quali_pace[t] *= car_retain
                self.team_race_pace[t] *= car_retain
                self.team_pace_short[t] *= car_retain
                self.team_pace_long[t] *= car_retain
                self.team_recent_pts[t] = car_retain * self.team_recent_pts[t] + (1.0 - car_retain) * 4.5
                # Softly decay reliability counts toward 13% overall DNF prior
                self.team_dnf_num[t] = rel_decay * self.team_dnf_num[t] + (1.0 - rel_decay) * 2.6
                self.team_dnf_den[t] = rel_decay * self.team_dnf_den[t] + (1.0 - rel_decay) * 20.0

            for k in list(self.team_circuit_pace.keys()):
                self.team_circuit_pace[k] *= trend_retain

            # Driver skill is persistent across seasons (retains ~94%)
            for d in list(self.driver_skill.keys()):
                self.driver_skill[d] *= 0.94
                self.driver_quali_skill[d] *= 0.94
                self.driver_race_skill[d] *= 0.94
                self.driver_form[d] *= 0.75
                self.driver_racecraft[d] *= 0.85

            self.team_races_in_season.clear()

        self.current_year = year

    def snapshot_features(
        self,
        driver: str,
        team: str,
        circuit_type: str,
        year: int,
        round_num: int,
        total_rounds: int = 24,
    ) -> dict[str, float]:
        """Extract strictly pre-race feature dictionary for a (driver, team, circuit) tuple."""
        t_quali = self.team_quali_pace[team]
        t_race = self.team_race_pace[team]
        t_trend = self.team_pace_short[team] - self.team_pace_long[team]
        t_dnf = self.team_dnf_num[team] / max(self.team_dnf_den[team], 1.0)
        t_pts = self.team_recent_pts[team]
        t_circ = self.team_circuit_pace[(team, circuit_type)]

        d_starts = self.driver_starts[driver]
        # Rookie prior: elite teams recruit top junior champions (e.g., Antonelli, Piastri),
        # so an unseen rookie receives a gentle seat-informed prior that updates quickly after Race 1.
        if d_starts == 0:
            d_skill = float(np.clip(0.18 * t_race - 0.12, -0.35, 0.20))
            d_q_skill = d_skill
            d_r_skill = d_skill
            d_form = t_race * 0.75
        else:
            d_skill = self.driver_skill[driver]
            d_q_skill = self.driver_quali_skill[driver]
            d_r_skill = self.driver_race_skill[driver]
            # If driver just switched to a new constructor, re-anchor form to the new car + driver skill
            if self.driver_last_team.get(driver) != team:
                d_form = t_race + DRIVER_WEIGHT_IN_PACE * d_skill
            else:
                d_form = self.driver_form[driver]

        d_craft = self.driver_racecraft[driver]
        d_dnf = self.driver_dnf_num[driver] / max(self.driver_dnf_den[driver], 1.0)
        d_excess_dnf = d_dnf - t_dnf
        d_circ = self.driver_circuit_skill[(driver, circuit_type)]
        stint_races = self.driver_team_stint[(driver, team)]

        # Combined car + driver pace prior
        car_composite = 0.55 * t_race + 0.45 * t_quali
        combined_prior = car_composite + DRIVER_WEIGHT_IN_PACE * d_skill

        return {
            "team_quali_pace": float(t_quali),
            "team_race_pace": float(t_race),
            "team_pace_trend": float(t_trend),
            "team_dnf_rate": float(t_dnf),
            "team_recent_pts_per_car": float(t_pts),
            "team_circuit_affinity": float(t_circ),
            "driver_skill": float(d_skill),
            "driver_quali_skill": float(d_q_skill),
            "driver_race_skill": float(d_r_skill),
            "driver_form_ewma": float(d_form),
            "driver_racecraft": float(d_craft),
            "driver_dnf_rate": float(d_dnf),
            "driver_excess_dnf_rate": float(d_excess_dnf),
            "driver_circuit_affinity": float(d_circ),
            "driver_experience": float(np.log1p(d_starts)),
            "races_with_team": float(np.log1p(stint_races)),
            "combined_pace_prior": float(combined_prior),
            "is_reg_reset_year": 1.0 if year in REGULATION_RESET_YEARS else 0.0,
            "round_progress": float(round_num) / max(float(total_rounds), 1.0),
        }

    def update_after_race(self, race_df: pd.DataFrame) -> None:
        """Update constructor and driver ratings using observed results from ONE completed race."""
        if race_df.empty:
            return

        year = int(race_df["Year"].iloc[0])
        round_num = int(race_df["Round"].iloc[0])
        circuit_type = str(race_df["CircuitType"].iloc[0])
        field_size = max(int(race_df["FieldSize"].iloc[0]), len(race_df), 18)
        is_reset_early = (year in REGULATION_RESET_YEARS) and (round_num <= 6)

        # Adaptive learning rates: faster adaptation early in a regulation reset
        alpha_car = 0.46 if is_reset_early else (0.30 if round_num <= 4 else 0.21)
        alpha_car_short = 0.52 if is_reset_early else 0.36
        alpha_car_long = 0.18 if is_reset_early else 0.10

        df = race_df.copy()

        # 1. Standardize qualifying pace within this weekend (higher = faster, zero-centered)
        if df["QualiPctGapToPole"].notna().sum() >= 6:
            q_neg = -df["QualiPctGapToPole"]
            q_med = q_neg.median()
            q_mad = (q_neg - q_med).abs().median()
            scale = max(q_mad * 1.4826, 0.35)
            df["quali_z"] = ((q_neg - q_med) / scale).clip(-2.8, 2.8)
        else:
            q_pos = df["QualiPosition"].fillna(field_size)
            df["quali_z"] = ((field_size + 1) / 2.0 - q_pos) / (field_size / 3.2)

        missing_q = df["quali_z"].isna()
        if missing_q.any():
            q_pos = df.loc[missing_q, "QualiPosition"].fillna(field_size)
            df.loc[missing_q, "quali_z"] = ((field_size + 1) / 2.0 - q_pos) / (field_size / 3.2)

        # 2. Standardize race finish score (higher = better finish, zero-centered)
        pos_clean = df["Position"].fillna(field_size)
        df["race_z"] = ((field_size + 1) / 2.0 - pos_clean) / (field_size / 3.2)

        # 3. Update Constructor ratings (subtracting pre-race driver skill so car pace is driver-adjusted!)
        for team, tdf in df.groupby("Team"):
            self.team_races_in_season[team] += 1
            seen_before = team in self.team_quali_pace and self.team_races_in_season[team] > 1
            eff_alpha = max(alpha_car, 0.55) if (not seen_before and round_num <= 2) else alpha_car

            # Driver-adjusted qualifying car pace
            adj_q = [
                float(r["quali_z"]) - DRIVER_WEIGHT_IN_PACE * self.driver_quali_skill[r["Driver"]]
                for _, r in tdf.iterrows()
                if pd.notna(r["quali_z"])
            ]
            if adj_q:
                adj_q.sort(reverse=True)
                team_q_obs = (0.58 * adj_q[0] + 0.42 * adj_q[-1]) if len(adj_q) > 1 else adj_q[0]
                self.team_quali_pace[team] = (1.0 - eff_alpha) * self.team_quali_pace[team] + eff_alpha * team_q_obs

            # Driver-adjusted race car pace (classified non-DNF finishers)
            finished_tdf = tdf[~tdf["IsDNF"].astype(bool)]
            if not finished_tdf.empty:
                adj_r = [
                    float(r["race_z"]) - DRIVER_WEIGHT_IN_PACE * self.driver_race_skill[r["Driver"]]
                    for _, r in finished_tdf.iterrows()
                ]
                adj_r.sort(reverse=True)
                team_r_obs = (0.58 * adj_r[0] + 0.42 * adj_r[-1]) if len(adj_r) > 1 else adj_r[0]
                self.team_race_pace[team] = (1.0 - eff_alpha) * self.team_race_pace[team] + eff_alpha * team_r_obs
                self.team_pace_short[team] = (1.0 - alpha_car_short) * self.team_pace_short[team] + alpha_car_short * team_r_obs
                self.team_pace_long[team] = (1.0 - alpha_car_long) * self.team_pace_long[team] + alpha_car_long * team_r_obs

                circ_res = team_r_obs - self.team_race_pace[team]
                key = (team, circuit_type)
                self.team_circuit_pace[key] = 0.80 * self.team_circuit_pace[key] + 0.20 * circ_res

            # Team points per car
            pts_per_car = float(tdf["TotalWeekendPoints"].mean())
            self.team_recent_pts[team] = (1.0 - eff_alpha) * self.team_recent_pts[team] + eff_alpha * pts_per_car

            # Total team DNF rate (consistent across 2018-2026 regardless of FIA status granularity)
            dnfs = float(tdf["IsDNF"].astype(bool).sum())
            entries = float(len(tdf))
            self.team_dnf_num[team] = 0.95 * self.team_dnf_num[team] + dnfs
            self.team_dnf_den[team] = 0.95 * self.team_dnf_den[team] + entries

        # 4. Update Car-Independent Driver Skill purely via Teammate Head-to-Head Bayesian Elo
        for team, tdf in df.groupby("Team"):
            rows = tdf.to_dict("records")
            if len(rows) == 2:
                a, b = rows[0], rows[1]
                da, db = a["Driver"], b["Driver"]

                # Rookies / newcomers have higher uncertainty -> faster Elo step in first 15 races
                lr_a = 0.22 if self.driver_starts[da] < 15 else 0.10
                lr_b = 0.22 if self.driver_starts[db] < 15 else 0.10

                # Qualifying H2H Elo update (zero-sum across teammates -> zero car bias)
                obs_q_diff = float(np.clip(a["quali_z"] - b["quali_z"], -2.2, 2.2))
                exp_q_diff = self.driver_quali_skill[da] - self.driver_quali_skill[db]
                err_q = obs_q_diff - exp_q_diff
                self.driver_quali_skill[da] += lr_a * err_q
                self.driver_quali_skill[db] -= lr_b * err_q

                # Race H2H Elo update (only when BOTH cars finish cleanly)
                if not bool(a["IsDNF"]) and not bool(b["IsDNF"]):
                    obs_r_diff = float(np.clip(a["race_z"] - b["race_z"], -2.2, 2.2))
                    exp_r_diff = self.driver_race_skill[da] - self.driver_race_skill[db]
                    err_r = obs_r_diff - exp_r_diff
                    self.driver_race_skill[da] += lr_a * err_r
                    self.driver_race_skill[db] -= lr_b * err_r

            # Update composite skill + per-driver metrics
            for row in rows:
                drv = row["Driver"]
                is_dnf = bool(row["IsDNF"])
                is_pit = bool(row.get("IsPitLaneStart", False))

                self.driver_quali_skill[drv] = float(np.clip(self.driver_quali_skill[drv], -2.5, 2.5))
                self.driver_race_skill[drv] = float(np.clip(self.driver_race_skill[drv], -2.5, 2.5))
                self.driver_skill[drv] = float(
                    0.45 * self.driver_quali_skill[drv] + 0.55 * self.driver_race_skill[drv]
                )

                # Overall recent form & circuit-type residual
                lr_form = 0.36 if self.driver_starts[drv] < 8 else 0.22
                if not is_dnf:
                    self.driver_form[drv] = (1.0 - lr_form) * self.driver_form[drv] + lr_form * float(row["race_z"])
                    exp_perf = self.team_race_pace[team] + DRIVER_WEIGHT_IN_PACE * self.driver_skill[drv]
                    circ_res = float(np.clip(float(row["race_z"]) - exp_perf, -1.8, 1.8))
                    ckey = (drv, circuit_type)
                    self.driver_circuit_skill[ckey] = 0.84 * self.driver_circuit_skill[ckey] + 0.16 * circ_res

                # Clean racecraft (positions gained from grid, excluding DNFs & pit-lane starts)
                if not is_dnf and not is_pit and pd.notna(row["GridPosition"]) and pd.notna(row["Position"]):
                    pos_gain = float(np.clip(row["GridPosition"] - row["Position"], -10.0, 10.0))
                    self.driver_racecraft[drv] = 0.82 * self.driver_racecraft[drv] + 0.18 * pos_gain

                # Driver overall DNF rate
                self.driver_dnf_num[drv] = 0.95 * self.driver_dnf_num[drv] + (1.0 if is_dnf else 0.0)
                self.driver_dnf_den[drv] = 0.95 * self.driver_dnf_den[drv] + 1.0

                # Career & team stint counters
                self.driver_starts[drv] += 1
                if self.driver_last_team.get(drv) == team:
                    self.driver_team_stint[(drv, team)] += 1
                else:
                    self.driver_team_stint[(drv, team)] = 1
                    self.driver_last_team[drv] = team


def replay_rating_state(race_results_df: pd.DataFrame) -> RatingState:
    """Fast chronological replay returning only the final RatingState (skips feature table emission)."""
    df = race_results_df.sort_values(["Year", "Round", "Position"], na_position="last")
    state = RatingState()
    for (year, _), race_df in df.groupby(["Year", "Round"], sort=True):
        state.start_new_season(int(year))
        state.update_after_race(race_df)
    return state


def build_chronological_race_features(
    race_results_df: pd.DataFrame,
) -> tuple[pd.DataFrame, RatingState]:
    """
    Walk strictly chronologically through all races, emitting leak-free pre-race
    features BEFORE updating ratings with each race's outcomes.
    """
    df = race_results_df.sort_values(["Year", "Round", "Position"], na_position="last").reset_index(
        drop=True
    )
    rounds_per_year = df.groupby("Year")["Round"].max().to_dict()

    state = RatingState()
    feature_rows = []

    for (year, rnd), race_df in df.groupby(["Year", "Round"], sort=True):
        year_int = int(year)
        rnd_int = int(rnd)
        state.start_new_season(year_int)
        total_rounds = int(rounds_per_year.get(year_int, 24))
        field_size = max(int(race_df["FieldSize"].iloc[0]), len(race_df), 18)

        # Step 1: Extract strictly PRE-RACE features for every entrant
        for _, row in race_df.iterrows():
            feats = state.snapshot_features(
                driver=row["Driver"],
                team=row["Team"],
                circuit_type=row["CircuitType"],
                year=year_int,
                round_num=rnd_int,
                total_rounds=total_rounds,
            )
            pos = float(row["Position"]) if pd.notna(row["Position"]) else float(field_size)
            target_race_score = ((field_size + 1) / 2.0 - pos) / (field_size / 3.2)

            feature_rows.append(
                {
                    "Year": year_int,
                    "Round": rnd_int,
                    "Race": row["Race"],
                    "CircuitId": row["CircuitId"],
                    "CircuitType": row["CircuitType"],
                    "Driver": row["Driver"],
                    "Team": row["Team"],
                    "FieldSize": field_size,
                    "HasSprint": bool(row.get("HasSprint", False)),
                    "TargetPosition": pos,
                    "TargetRaceScore": float(target_race_score),
                    "TargetPoints": float(row["Points"]),
                    "TargetSprintPoints": float(row.get("SprintPoints", 0.0)),
                    "TargetTotalWeekendPoints": float(row["TotalWeekendPoints"]),
                    "TargetIsDNF": int(bool(row["IsDNF"])),
                    "TargetIsMechanicalDNF": int(bool(row["IsMechanicalDNF"])),
                    **feats,
                }
            )

        # Step 2: Update ratings ONLY AFTER pre-race features are recorded
        state.update_after_race(race_df)

    features_df = pd.DataFrame(feature_rows)
    return features_df, state


def export_rating_tables(
    state: RatingState, active_grid: list[dict[str, str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export current end-of-dataset driver skill and constructor pace leaderboards."""
    active_drivers = {row["Driver"]: row["Team"] for row in active_grid}
    active_teams = sorted({row["Team"] for row in active_grid})

    drv_rows = []
    for drv, team in active_drivers.items():
        starts = state.driver_starts[drv]
        snap = state.snapshot_features(drv, team, "balanced", state.current_year or 2026, 24)
        drv_rows.append(
            {
                "Driver": drv,
                "Team": team,
                "DriverSkill": round(snap["driver_skill"], 4),
                "QualiSkill": round(snap["driver_quali_skill"], 4),
                "RaceSkill": round(snap["driver_race_skill"], 4),
                "Racecraft": round(snap["driver_racecraft"], 4),
                "DriverDNFRate": round(snap["driver_dnf_rate"], 4),
                "TeamPace": round(snap["team_race_pace"], 4),
                "CombinedPrior": round(snap["combined_pace_prior"], 4),
                "CareerStartsTracked": int(starts),
            }
        )
    driver_ratings_df = (
        pd.DataFrame(drv_rows).sort_values("DriverSkill", ascending=False).reset_index(drop=True)
    )

    team_rows = []
    for team in active_teams:
        dnf_rate = state.team_dnf_num[team] / max(state.team_dnf_den[team], 1.0)
        team_rows.append(
            {
                "Team": team,
                "TeamRacePace": round(state.team_race_pace[team], 4),
                "TeamQualiPace": round(state.team_quali_pace[team], 4),
                "TeamPaceTrend": round(state.team_pace_short[team] - state.team_pace_long[team], 4),
                "RecentPtsPerCar": round(state.team_recent_pts[team], 2),
                "TeamDNFRate": round(dnf_rate, 4),
            }
        )
    constructor_ratings_df = (
        pd.DataFrame(team_rows).sort_values("TeamRacePace", ascending=False).reset_index(drop=True)
    )

    return driver_ratings_df, constructor_ratings_df
