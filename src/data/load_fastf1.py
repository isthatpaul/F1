"""FastF1 session loader with Sprint, Qualifying, and accurate DNF/grid parsing."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from src.utils.config import (
    DEFAULT_END_YEAR,
    DEFAULT_START_YEAR,
    normalize_driver_name,
    normalize_team_name,
    parse_dnf_status,
)

warnings.filterwarnings("ignore")


def load_season_results(year: int, cache_dir: str = "cache", include_sprints: bool = True) -> pd.DataFrame:
    """
    Load Grand Prix (and optionally Sprint) race results for a given F1 season via FastF1.
    """
    import fastf1

    cache_path = os.path.abspath(cache_dir)
    os.makedirs(cache_path, exist_ok=True)
    fastf1.Cache.enable_cache(cache_path)

    schedule = fastf1.get_event_schedule(year)
    all_results = []

    for race_idx, (_, race) in enumerate(schedule.iterrows(), start=1):
        event_format = str(race.get("EventFormat", "")).lower()
        if "testing" in event_format:
            continue

        race_name = race.get("EventName", f"Round {race_idx}")
        round_number = int(race.get("RoundNumber", race_idx))

        try:
            session = fastf1.get_session(year, round_number, "R")
            session.load(telemetry=False, weather=False, messages=False)
            if session.results is None or len(session.results) == 0:
                continue

            results = session.results.copy()
            grid_size = len(results)
            results["Race"] = race_name
            results["Round"] = round_number
            results["Year"] = year
            results["Date"] = race.get("EventDate", pd.NaT)

            name_col = "FullName" if "FullName" in results.columns else "BroadcastName"
            results["Driver"] = results[name_col].apply(normalize_driver_name)
            results["TeamRaw"] = results.get("TeamName", "Unknown")
            results["Team"] = results["TeamRaw"].apply(normalize_team_name)
            results["Position"] = pd.to_numeric(results.get("Position"), errors="coerce")
            raw_grid = pd.to_numeric(results.get("GridPosition"), errors="coerce")
            results["GridPositionRaw"] = raw_grid
            results["IsPitLaneStart"] = raw_grid == 0
            results["GridPosition"] = np.where(raw_grid == 0, grid_size, raw_grid)
            results["Points"] = pd.to_numeric(results.get("Points"), errors="coerce").fillna(0.0)
            results["Status"] = results.get("Status", "Finished")
            classified = results.get("ClassifiedPosition", pd.Series([""] * len(results)))

            dnf_flags = [
                parse_dnf_status(st, cp) for st, cp in zip(results["Status"], classified)
            ]
            results["IsDNF"] = [d[0] for d in dnf_flags]
            results["IsMechanicalDNF"] = [d[1] for d in dnf_flags]
            results["SprintPoints"] = 0.0
            results["HasSprint"] = False

            # Load Sprint session points if applicable
            if include_sprints and "sprint" in event_format:
                try:
                    sprint_session = fastf1.get_session(year, round_number, "S")
                    sprint_session.load(telemetry=False, weather=False, messages=False)
                    if sprint_session.results is not None and len(sprint_session.results) > 0:
                        sres = sprint_session.results.copy()
                        s_name_col = "FullName" if "FullName" in sres.columns else "BroadcastName"
                        sres["Driver"] = sres[s_name_col].apply(normalize_driver_name)
                        s_pts = sres.set_index("Driver")["Points"].to_dict()
                        results["SprintPoints"] = results["Driver"].map(s_pts).fillna(0.0)
                        results["HasSprint"] = True
                except Exception:
                    pass

            results["TotalWeekendPoints"] = results["Points"] + results["SprintPoints"]
            all_results.append(results)
        except Exception as e:
            print(f"Skipping {year} Round {round_number} ({race_name}): {e}")

    if not all_results:
        raise ValueError(f"No race data loaded for {year}")

    cols = [
        "Year",
        "Round",
        "Race",
        "Date",
        "Driver",
        "TeamRaw",
        "Team",
        "Position",
        "GridPositionRaw",
        "GridPosition",
        "IsPitLaneStart",
        "Points",
        "SprintPoints",
        "TotalWeekendPoints",
        "HasSprint",
        "Status",
        "IsDNF",
        "IsMechanicalDNF",
    ]
    season_df = pd.concat(all_results, ignore_index=True)
    return season_df[[c for c in cols if c in season_df.columns]].drop_duplicates()


def load_multiple_seasons(years: list[int], cache_dir: str = "cache") -> pd.DataFrame:
    """Load multiple seasons of F1 data via FastF1."""
    frames = [load_season_results(y, cache_dir=cache_dir) for y in years]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    # Prefer the faster Jolpica-F1 loader when invoked as a CLI script
    from src.data.fetch_data import fetch_and_merge_seasons

    fetch_and_merge_seasons(DEFAULT_START_YEAR, DEFAULT_END_YEAR)
