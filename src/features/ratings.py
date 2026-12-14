"""Chronological, leak-free Dual Rating Engine separating Driver Skill from Constructor Pace,
enriched with Circuit DNA, Regulation-Era Car Fit, and Race Strategy Execution trackers.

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

from src.utils.config import (
    REGULATION_RESET_YEARS,
    get_circuit_profile,
    get_regulation_era,
)

# Core season-simulation features strictly available BEFORE race start (zero target leakage)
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
    "driver_recent_h2h",
    "driver_form_ewma",
    "driver_short_form",
    "driver_racecraft",
    "driver_dnf_rate",
    "driver_excess_dnf_rate",
    "driver_circuit_affinity",
    "combined_pace_prior",
    "is_reg_reset_year",
    "round_progress",
]

# Extended per-race features available PRE-WEEKEND (strictly driver/car x track interactions;
# omits raw experience/tenure shortcuts that bias against young phenoms in fast cars)
PER_RACE_PRE_WEEKEND_COLS = RACE_FEATURE_COLS + [
    "team_era_pace",
    "team_sunday_conversion",
    "team_strategy_gain",
    "driver_sunday_edge",
    "team_track_fit",
    "driver_exact_track_affinity",
    "team_exact_track_affinity",
    "strategy_x_tyre_deg",
]

# Post-Qualifying / Race-Day features (Saturday Night -> Sunday Grand Prix, Grid Locked)
PER_RACE_POST_QUALI_COLS = PER_RACE_PRE_WEEKEND_COLS + [
    "grid_z",
    "quali_gap_to_pole",
    "quali_pace_z_today",
    "quali_vs_teammate_today",
    "is_pit_lane_start",
    "grid_x_overtaking_diff",
    "pace_over_grid_passable",
]

# Qualifying-specific feature columns (for predicting Saturday Qualifying Grid)
QUALI_FEATURE_COLS = [
    "team_quali_pace",
    "team_race_pace",
    "team_era_pace",
    "team_pace_trend",
    "driver_quali_skill",
    "driver_skill",
    "driver_recent_h2h",
    "driver_form_ewma",
    "driver_short_form",
    "team_track_fit",
    "driver_exact_track_affinity",
    "team_exact_track_affinity",
    "combined_pace_prior",
]

DRIVER_WEIGHT_IN_PACE = 0.35


@dataclass
class RatingState:
    """Mutable chronological state of constructor, driver, regulation-era, and circuit ratings."""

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

    # Regulation-era scoped car characteristics & strategy execution
    team_era_pace: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_era_df_resid: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_era_pwr_resid: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_era_deg_resid: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_strategy_gain: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_exact_track: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))

    # Circuit historical attrition (Bayesian-smoothed prior = 15% over 20 pseudo-entries)
    circuit_dnf_num: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 3.0))
    circuit_dnf_den: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 20.0))

    # Driver ratings (zero-centered teammate-adjusted skill; higher = stronger)
    driver_skill: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_quali_skill: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_race_skill: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_recent_h2h: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_form: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_short_form: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_racecraft: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    driver_dnf_num: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 2.6))
    driver_dnf_den: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 20.0))
    driver_circuit_skill: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    driver_exact_track: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    driver_starts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    driver_team_stint: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    driver_last_team: dict[str, str] = field(default_factory=dict)

    current_year: int | None = None
    current_era: str | None = None

    def start_new_season(self, year: int) -> None:
        """Apply inter-season mean reversion (stronger during major regulation resets)."""
        new_era = get_regulation_era(year)
        if self.current_year is not None and year != self.current_year:
            is_reset = year in REGULATION_RESET_YEARS
            era_changed = (self.current_era is not None) and (new_era != self.current_era)
            car_retain = 0.35 if is_reset else 0.82
            trend_retain = 0.15 if is_reset else 0.45
            rel_decay = 0.50 if is_reset else 0.78

            for t in list(self.team_quali_pace.keys()):
                self.team_quali_pace[t] *= car_retain
                self.team_race_pace[t] *= car_retain
                self.team_pace_short[t] *= car_retain
                self.team_pace_long[t] *= car_retain
                self.team_recent_pts[t] = car_retain * self.team_recent_pts[t] + (1.0 - car_retain) * 4.5
                self.team_dnf_num[t] = rel_decay * self.team_dnf_num[t] + (1.0 - rel_decay) * 2.6
                self.team_dnf_den[t] = rel_decay * self.team_dnf_den[t] + (1.0 - rel_decay) * 20.0
                self.team_strategy_gain[t] *= (0.45 if is_reset else 0.80)

                # Current-regulation car characteristics reset cleanly on era change, persist within era
                if era_changed:
                    self.team_era_pace[t] = 0.0
                    self.team_era_df_resid[t] = 0.0
                    self.team_era_pwr_resid[t] = 0.0
                    self.team_era_deg_resid[t] = 0.0
                else:
                    self.team_era_pace[t] *= 0.85
                    self.team_era_df_resid[t] *= 0.78
                    self.team_era_pwr_resid[t] *= 0.78
                    self.team_era_deg_resid[t] *= 0.78

            for k in list(self.team_circuit_pace.keys()):
                self.team_circuit_pace[k] *= trend_retain
            for k in list(self.team_exact_track.keys()):
                self.team_exact_track[k] *= (0.20 if era_changed else 0.78)

            # Driver skill regresses modestly to prevent multi-year Elo inflation, and faster
            # for young drivers (< 45 starts) or on regulation resets so sophomore breakouts adapt quickly
            for d in list(self.driver_skill.keys()):
                is_young = self.driver_starts[d] < 45
                skill_retain = 0.62 if (is_young or is_reset) else 0.84
                self.driver_skill[d] *= skill_retain
                self.driver_quali_skill[d] *= skill_retain
                self.driver_race_skill[d] *= skill_retain
                self.driver_recent_h2h[d] *= (0.35 if (is_young or is_reset) else 0.55)
                self.driver_form[d] *= (0.45 if is_reset else 0.72)
                self.driver_short_form[d] *= (0.35 if is_reset else 0.60)
                self.driver_racecraft[d] *= 0.85
            for k in list(self.driver_exact_track.keys()):
                self.driver_exact_track[k] *= 0.88

            self.team_races_in_season.clear()

        self.current_year = year
        self.current_era = new_era

    def snapshot_features(
        self,
        driver: str,
        team: str,
        circuit_type: str,
        year: int,
        round_num: int,
        total_rounds: int = 24,
        circuit_id: str = "",
        grid_pos: float | None = None,
        quali_gap_to_pole: float | None = None,
        quali_pace_z_today: float | None = None,
        quali_vs_teammate_today: float | None = None,
        is_pit_lane_start: bool = False,
        field_size: int = 20,
    ) -> dict[str, float]:
        """Extract strictly pre-race feature dictionary for a (driver, team, circuit) tuple."""
        t_quali = self.team_quali_pace[team]
        t_race = self.team_race_pace[team]
        t_trend = self.team_pace_short[team] - self.team_pace_long[team]
        t_dnf = self.team_dnf_num[team] / max(self.team_dnf_den[team], 1.0)
        t_pts = self.team_recent_pts[team]
        t_circ = self.team_circuit_pace[(team, circuit_type)]

        d_starts = self.driver_starts[driver]
        if d_starts == 0:
            d_skill = float(np.clip(0.18 * t_race - 0.12, -0.35, 0.20))
            d_q_skill = d_skill
            d_r_skill = d_skill
            d_recent_h2h = 0.0
            d_form = t_race * 0.75
            d_short_form = d_form
        else:
            d_skill = self.driver_skill[driver]
            d_q_skill = self.driver_quali_skill[driver]
            d_r_skill = self.driver_race_skill[driver]
            d_recent_h2h = self.driver_recent_h2h[driver]
            if self.driver_last_team.get(driver) != team:
                d_form = t_race + DRIVER_WEIGHT_IN_PACE * d_skill
                d_short_form = d_form
            else:
                d_form = self.driver_form[driver]
                d_short_form = self.driver_short_form[driver]

        d_craft = self.driver_racecraft[driver]
        d_dnf = self.driver_dnf_num[driver] / max(self.driver_dnf_den[driver], 1.0)
        d_excess_dnf = d_dnf - t_dnf
        d_circ = self.driver_circuit_skill[(driver, circuit_type)]
        stint_races = self.driver_team_stint[(driver, team)]

        # Blend persistent skill with fast recent H2H so in-season breakouts reflect immediately
        eff_driver_skill = 0.65 * d_skill + 0.35 * d_recent_h2h
        car_composite = 0.55 * t_race + 0.45 * t_quali
        combined_prior = car_composite + DRIVER_WEIGHT_IN_PACE * eff_driver_skill

        # Circuit engineering DNA & regulation-era car fit
        cprof = get_circuit_profile(circuit_id)
        c_df = float(cprof["downforce"])
        c_pwr = float(cprof["power"])
        c_deg = float(cprof["tyre_deg"])
        c_ovt = float(cprof["overtaking_diff"])
        c_stops = float(cprof["typical_stops"])
        cid_key = str(circuit_id or "").lower().strip()
        c_hist_dnf = self.circuit_dnf_num[cid_key] / max(self.circuit_dnf_den[cid_key], 1.0)

        t_era_pace = self.team_era_pace[team]
        t_sunday_conv = t_race - t_quali
        t_strat_gain = self.team_strategy_gain[team]
        d_sunday_edge = d_r_skill - d_q_skill
        t_track_fit = (
            self.team_era_df_resid[team] * (c_df - 0.5)
            + self.team_era_pwr_resid[team] * (c_pwr - 0.5)
            + self.team_era_deg_resid[team] * (c_deg - 0.5)
        )
        d_exact_track = self.driver_exact_track[(driver, cid_key)]
        t_exact_track = self.team_exact_track[(team, cid_key)]
        strat_x_deg = (t_sunday_conv + 0.5 * d_sunday_edge) * c_deg

        # Optional post-qualifying grid & Saturday pace telemetry features
        fsize = max(int(field_size), 18)
        if grid_pos is not None and pd.notna(grid_pos):
            grid_z = float(((fsize + 1) / 2.0 - float(grid_pos)) / (fsize / 3.2))
            if quali_gap_to_pole is not None and pd.notna(quali_gap_to_pole):
                q_gap = float(np.clip(quali_gap_to_pole, 0.0, 6.0))
            else:
                q_gap = float(np.clip((float(grid_pos) - 1.0) * 0.11, 0.0, 4.5))
            q_pace_z = float(quali_pace_z_today) if (quali_pace_z_today is not None and pd.notna(quali_pace_z_today)) else grid_z
            q_vs_tm = float(quali_vs_teammate_today) if (quali_vs_teammate_today is not None and pd.notna(quali_vs_teammate_today)) else 0.0
            grid_x_ovt = grid_z * c_ovt
            pace_over_grid = (0.5 * combined_prior + 0.5 * q_pace_z - grid_z) * (1.0 - 0.75 * c_ovt)
        else:
            grid_z = 0.0
            q_gap = 1.1
            q_pace_z = 0.0
            q_vs_tm = 0.0
            grid_x_ovt = 0.0
            pace_over_grid = 0.0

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
            "driver_recent_h2h": float(d_recent_h2h),
            "driver_form_ewma": float(d_form),
            "driver_short_form": float(d_short_form),
            "driver_racecraft": float(d_craft),
            "driver_dnf_rate": float(d_dnf),
            "driver_excess_dnf_rate": float(d_excess_dnf),
            "driver_circuit_affinity": float(d_circ),
            "driver_experience": float(np.log1p(d_starts)),
            "races_with_team": float(np.log1p(stint_races)),
            "combined_pace_prior": float(combined_prior),
            "is_reg_reset_year": 1.0 if year in REGULATION_RESET_YEARS else 0.0,
            "round_progress": float(round_num) / max(float(total_rounds), 1.0),
            # Per-race circuit DNA, era car fit, and strategy features
            "circuit_downforce": c_df,
            "circuit_power": c_pwr,
            "circuit_tyre_deg": c_deg,
            "circuit_overtaking_diff": c_ovt,
            "circuit_typical_stops": c_stops,
            "circuit_hist_dnf_rate": float(c_hist_dnf),
            "team_era_pace": float(t_era_pace),
            "team_sunday_conversion": float(t_sunday_conv),
            "team_strategy_gain": float(t_strat_gain),
            "driver_sunday_edge": float(d_sunday_edge),
            "team_track_fit": float(t_track_fit),
            "driver_exact_track_affinity": float(d_exact_track),
            "team_exact_track_affinity": float(t_exact_track),
            "strategy_x_tyre_deg": float(strat_x_deg),
            # Post-qualifying features
            "grid_z": float(grid_z),
            "quali_gap_to_pole": float(q_gap),
            "quali_pace_z_today": float(q_pace_z),
            "quali_vs_teammate_today": float(q_vs_tm),
            "is_pit_lane_start": 1.0 if is_pit_lane_start else 0.0,
            "grid_x_overtaking_diff": float(grid_x_ovt),
            "pace_over_grid_passable": float(pace_over_grid),
        }

    def update_after_race(self, race_df: pd.DataFrame) -> None:
        """Update constructor, driver, era-fit, and circuit ratings after ONE completed race."""
        if race_df.empty:
            return

        year = int(race_df["Year"].iloc[0])
        round_num = int(race_df["Round"].iloc[0])
        circuit_type = str(race_df["CircuitType"].iloc[0])
        circuit_id = str(race_df["CircuitId"].iloc[0]).lower().strip()
        cprof = get_circuit_profile(circuit_id)
        field_size = max(int(race_df["FieldSize"].iloc[0]), len(race_df), 18)
        is_reset_early = (year in REGULATION_RESET_YEARS) and (round_num <= 6)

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

        # Update circuit historical attrition
        race_dnfs = float(df["IsDNF"].astype(bool).sum())
        self.circuit_dnf_num[circuit_id] = 0.92 * self.circuit_dnf_num[circuit_id] + race_dnfs
        self.circuit_dnf_den[circuit_id] = 0.92 * self.circuit_dnf_den[circuit_id] + float(len(df))

        # 3. Update Constructor ratings (subtracting pre-race driver skill so car pace is driver-adjusted!)
        for team, tdf in df.groupby("Team"):
            self.team_races_in_season[team] += 1
            seen_before = team in self.team_quali_pace and self.team_races_in_season[team] > 1
            eff_alpha = max(alpha_car, 0.55) if (not seen_before and round_num <= 2) else alpha_car

            adj_q = [
                float(r["quali_z"]) - DRIVER_WEIGHT_IN_PACE * self.driver_quali_skill[r["Driver"]]
                for _, r in tdf.iterrows()
                if pd.notna(r["quali_z"])
            ]
            if adj_q:
                adj_q.sort(reverse=True)
                team_q_obs = (0.58 * adj_q[0] + 0.42 * adj_q[-1]) if len(adj_q) > 1 else adj_q[0]
                self.team_quali_pace[team] = (1.0 - eff_alpha) * self.team_quali_pace[team] + eff_alpha * team_q_obs

            finished_tdf = tdf[~tdf["IsDNF"].astype(bool)]
            if not finished_tdf.empty:
                adj_r = [
                    float(r["race_z"]) - DRIVER_WEIGHT_IN_PACE * self.driver_race_skill[r["Driver"]]
                    for _, r in finished_tdf.iterrows()
                ]
                adj_r.sort(reverse=True)
                team_r_obs = (0.58 * adj_r[0] + 0.42 * adj_r[-1]) if len(adj_r) > 1 else adj_r[0]

                # Capture regulation-era track-characteristic residuals BEFORE overwriting baseline
                era_res = float(np.clip(team_r_obs - self.team_era_pace[team], -1.8, 1.8))
                if cprof["downforce"] >= 0.68:
                    self.team_era_df_resid[team] = 0.78 * self.team_era_df_resid[team] + 0.22 * era_res
                elif cprof["downforce"] <= 0.40:
                    self.team_era_df_resid[team] = 0.82 * self.team_era_df_resid[team] - 0.18 * era_res

                if cprof["power"] >= 0.72:
                    self.team_era_pwr_resid[team] = 0.78 * self.team_era_pwr_resid[team] + 0.22 * era_res
                elif cprof["power"] <= 0.40:
                    self.team_era_pwr_resid[team] = 0.82 * self.team_era_pwr_resid[team] - 0.18 * era_res

                if cprof["tyre_deg"] >= 0.72:
                    self.team_era_deg_resid[team] = 0.78 * self.team_era_deg_resid[team] + 0.22 * era_res

                self.team_race_pace[team] = (1.0 - eff_alpha) * self.team_race_pace[team] + eff_alpha * team_r_obs
                self.team_era_pace[team] = (1.0 - eff_alpha) * self.team_era_pace[team] + eff_alpha * team_r_obs
                self.team_pace_short[team] = (1.0 - alpha_car_short) * self.team_pace_short[team] + alpha_car_short * team_r_obs
                self.team_pace_long[team] = (1.0 - alpha_car_long) * self.team_pace_long[team] + alpha_car_long * team_r_obs

                circ_res = float(np.clip(team_r_obs - self.team_race_pace[team], -1.8, 1.8))
                self.team_circuit_pace[(team, circuit_type)] = 0.80 * self.team_circuit_pace[(team, circuit_type)] + 0.20 * circ_res
                self.team_exact_track[(team, circuit_id)] = 0.75 * self.team_exact_track[(team, circuit_id)] + 0.25 * circ_res

                # Pit-wall & Sunday strategy gain (clean grid-to-finish delta, weighted more on multi-stop tracks)
                clean_fin = finished_tdf[~finished_tdf["IsPitLaneStart"].astype(bool)]
                if not clean_fin.empty:
                    avg_gain = float(
                        np.clip((clean_fin["GridPosition"] - clean_fin["Position"]).mean(), -8.0, 8.0)
                    )
                    strat_alpha = 0.22 if cprof["typical_stops"] >= 2.0 else 0.14
                    self.team_strategy_gain[team] = (
                        (1.0 - strat_alpha) * self.team_strategy_gain[team] + strat_alpha * avg_gain
                    )

            pts_per_car = float(tdf["TotalWeekendPoints"].mean())
            self.team_recent_pts[team] = (1.0 - eff_alpha) * self.team_recent_pts[team] + eff_alpha * pts_per_car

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

                # Young drivers (< 45 starts) or early reg-reset rounds adapt much faster
                lr_a = 0.28 if (self.driver_starts[da] < 45 or is_reset_early) else 0.14
                lr_b = 0.28 if (self.driver_starts[db] < 45 or is_reset_early) else 0.14

                obs_q_diff = float(np.clip(a["quali_z"] - b["quali_z"], -2.2, 2.2))
                exp_q_diff = self.driver_quali_skill[da] - self.driver_quali_skill[db]
                err_q = obs_q_diff - exp_q_diff
                self.driver_quali_skill[da] += lr_a * err_q
                self.driver_quali_skill[db] -= lr_b * err_q

                h2h_obs_a = 0.45 * obs_q_diff
                if not bool(a["IsDNF"]) and not bool(b["IsDNF"]):
                    obs_r_diff = float(np.clip(a["race_z"] - b["race_z"], -2.2, 2.2))
                    exp_r_diff = self.driver_race_skill[da] - self.driver_race_skill[db]
                    err_r = obs_r_diff - exp_r_diff
                    self.driver_race_skill[da] += lr_a * err_r
                    self.driver_race_skill[db] -= lr_b * err_r
                    h2h_obs_a += 0.55 * obs_r_diff
                else:
                    h2h_obs_a = obs_q_diff

                # Fast 3-5 race teammate momentum tracker (detects sudden breakouts like Antonelli 2026)
                alpha_h2h = 0.48 if (self.driver_starts[da] < 45 or is_reset_early) else 0.34
                self.driver_recent_h2h[da] = float(
                    np.clip((1.0 - alpha_h2h) * self.driver_recent_h2h[da] + alpha_h2h * h2h_obs_a, -2.0, 2.0)
                )
                self.driver_recent_h2h[db] = float(
                    np.clip((1.0 - alpha_h2h) * self.driver_recent_h2h[db] - alpha_h2h * h2h_obs_a, -2.0, 2.0)
                )

            for row in rows:
                drv = row["Driver"]
                is_dnf = bool(row["IsDNF"])
                is_pit = bool(row.get("IsPitLaneStart", False))

                self.driver_quali_skill[drv] = float(np.clip(self.driver_quali_skill[drv], -2.0, 2.0))
                self.driver_race_skill[drv] = float(np.clip(self.driver_race_skill[drv], -2.0, 2.0))
                self.driver_skill[drv] = float(
                    0.45 * self.driver_quali_skill[drv] + 0.55 * self.driver_race_skill[drv]
                )

                lr_form = 0.46 if (self.driver_starts[drv] < 10 or is_reset_early) else 0.26
                lr_short = 0.62 if is_reset_early else 0.45
                if not is_dnf:
                    self.driver_form[drv] = (1.0 - lr_form) * self.driver_form[drv] + lr_form * float(row["race_z"])
                    self.driver_short_form[drv] = (1.0 - lr_short) * self.driver_short_form[drv] + lr_short * float(row["race_z"])
                    exp_perf = self.team_race_pace[team] + DRIVER_WEIGHT_IN_PACE * self.driver_skill[drv]
                    circ_res = float(np.clip(float(row["race_z"]) - exp_perf, -1.8, 1.8))
                    self.driver_circuit_skill[(drv, circuit_type)] = (
                        0.84 * self.driver_circuit_skill[(drv, circuit_type)] + 0.16 * circ_res
                    )
                    self.driver_exact_track[(drv, circuit_id)] = (
                        0.76 * self.driver_exact_track[(drv, circuit_id)] + 0.24 * circ_res
                    )

                if not is_dnf and not is_pit and pd.notna(row["GridPosition"]) and pd.notna(row["Position"]):
                    pos_gain = float(np.clip(row["GridPosition"] - row["Position"], -10.0, 10.0))
                    self.driver_racecraft[drv] = 0.82 * self.driver_racecraft[drv] + 0.18 * pos_gain

                self.driver_dnf_num[drv] = 0.95 * self.driver_dnf_num[drv] + (1.0 if is_dnf else 0.0)
                self.driver_dnf_den[drv] = 0.95 * self.driver_dnf_den[drv] + 1.0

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
    features (plus Saturday-night grid features for post-qualifying modeling)
    BEFORE updating ratings with each race's outcomes.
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

        # Compute Saturday Qualifying standardized pace & teammate delta (strictly Saturday-night telemetry)
        if race_df["QualiPctGapToPole"].notna().sum() >= 6:
            q_neg = -race_df["QualiPctGapToPole"]
            q_med = q_neg.median()
            q_mad = (q_neg - q_med).abs().median()
            q_scale = max(q_mad * 1.4826, 0.35)
            q_z_series = ((q_neg - q_med) / q_scale).clip(-2.8, 2.8)
        else:
            q_pos_s = race_df["QualiPosition"].fillna(field_size)
            q_z_series = ((field_size + 1) / 2.0 - q_pos_s) / (field_size / 3.2)

        q_z_map = {}
        for idx_r, row in race_df.iterrows():
            val = q_z_series.loc[idx_r]
            if pd.isna(val):
                qp = float(row["QualiPosition"]) if pd.notna(row["QualiPosition"]) else float(field_size)
                val = ((field_size + 1) / 2.0 - qp) / (field_size / 3.2)
            q_z_map[row["Driver"]] = float(val)

        team_q_mean = {}
        for t_name, t_grp in race_df.groupby("Team"):
            team_q_mean[t_name] = float(np.mean([q_z_map[d] for d in t_grp["Driver"]]))

        # Step 1: Extract strictly PRE-RACE features for every entrant
        for _, row in race_df.iterrows():
            drv_name = row["Driver"]
            tm_name = row["Team"]
            q_pace_today = q_z_map[drv_name]
            q_vs_tm_today = float(np.clip(2.0 * (q_pace_today - team_q_mean[tm_name]), -2.2, 2.2))

            feats = state.snapshot_features(
                driver=drv_name,
                team=tm_name,
                circuit_type=row["CircuitType"],
                year=year_int,
                round_num=rnd_int,
                total_rounds=total_rounds,
                circuit_id=row["CircuitId"],
                grid_pos=row["GridPosition"],
                quali_gap_to_pole=row.get("QualiPctGapToPole"),
                quali_pace_z_today=q_pace_today,
                quali_vs_teammate_today=q_vs_tm_today,
                is_pit_lane_start=bool(row.get("IsPitLaneStart", False)),
                field_size=field_size,
            )
            pos = float(row["Position"]) if pd.notna(row["Position"]) else float(field_size)
            q_pos = float(row["QualiPosition"]) if pd.notna(row.get("QualiPosition")) else float(row["GridPosition"])
            target_race_score = ((field_size + 1) / 2.0 - pos) / (field_size / 3.2)
            target_quali_score = ((field_size + 1) / 2.0 - q_pos) / (field_size / 3.2)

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
                    "GridPosition": float(row["GridPosition"]),
                    "QualiPosition": q_pos,
                    "TargetPosition": pos,
                    "TargetRaceScore": float(target_race_score),
                    "TargetQualiScore": float(target_quali_score),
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
                "TeamEraPace": round(state.team_era_pace[team], 4),
                "TeamPaceTrend": round(state.team_pace_short[team] - state.team_pace_long[team], 4),
                "StrategyGain": round(state.team_strategy_gain[team], 3),
                "RecentPtsPerCar": round(state.team_recent_pts[team], 2),
                "TeamDNFRate": round(dnf_rate, 4),
            }
        )
    constructor_ratings_df = (
        pd.DataFrame(team_rows).sort_values("TeamRacePace", ascending=False).reset_index(drop=True)
    )

    return driver_ratings_df, constructor_ratings_df
