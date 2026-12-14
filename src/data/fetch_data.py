"""Multi-season F1 data ingestion via Jolpica-F1 (Ergast-compatible) API.

Fetches Grand Prix race results, Sprint race results, and Qualifying lap times
with local JSON caching, accurate DNF parsing, pit-lane start flags, and
canonical team/driver normalization.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    DEFAULT_END_YEAR,
    DEFAULT_START_YEAR,
    PROCESSED_DIR,
    RAW_DIR,
    classify_circuit,
    normalize_driver_name,
    normalize_team_name,
    parse_dnf_status,
)

BASE_URL = "https://api.jolpi.ca/ergast/f1"


def parse_lap_time_seconds(time_str: str | None) -> float:
    """Convert qualifying lap time string (e.g., '1:28.456' or '58.123') to seconds."""
    if not time_str or not isinstance(time_str, str):
        return np.nan
    s = time_str.strip()
    if not s:
        return np.nan
    try:
        if ":" in s:
            mins, secs = s.split(":", 1)
            return int(mins) * 60.0 + float(secs)
        return float(s)
    except ValueError:
        return np.nan


def _fetch_json(url: str, cache_file: Path, force_refresh: bool = False) -> dict:
    """Fetch JSON from Jolpica API with on-disk caching and exponential backoff."""
    if cache_file.exists() and not force_refresh:
        with cache_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "F1-Championship-Predictor/2.0"}

    last_err: Exception | None = None
    for attempt in range(7):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            with cache_file.open("w", encoding="utf-8") as f:
                json.dump(data, f)
            time.sleep(0.9)  # Stay safely below Jolpica burst limits
            return data
        except urllib.error.HTTPError as e:
            last_err = e
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and retry_after.isdigit():
                wait = float(retry_after) + 1.0
            elif e.code == 429:
                wait = min(6.0 * (2**attempt), 60.0)
            else:
                wait = 2.0 * (attempt + 1)
            time.sleep(wait)
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _fetch_paginated_races(
    year: int, endpoint: str, cache_dir: Path, force_refresh: bool = False
) -> list[dict]:
    """Fetch all paginated race objects for a given season and endpoint."""
    races_by_round: dict[int, dict] = {}
    offset = 0
    limit = 100

    while True:
        url = f"{BASE_URL}/{year}/{endpoint}.json?limit={limit}&offset={offset}"
        cache_file = cache_dir / f"{year}_{endpoint}_offset{offset}.json"
        payload = _fetch_json(url, cache_file, force_refresh=force_refresh)

        mr_data = payload.get("MRData", {})
        total = int(mr_data.get("total", 0))
        races = mr_data.get("RaceTable", {}).get("Races", [])

        if not races:
            break

        list_key = {
            "results": "Results",
            "sprint": "SprintResults",
            "qualifying": "QualifyingResults",
        }[endpoint]

        for race in races:
            rnd = int(race["round"])
            if rnd not in races_by_round:
                races_by_round[rnd] = dict(race)
                races_by_round[rnd][list_key] = list(race.get(list_key, []))
            else:
                races_by_round[rnd][list_key].extend(race.get(list_key, []))

        offset += limit
        if offset >= total:
            break

    return [races_by_round[r] for r in sorted(races_by_round)]


def fetch_season_data(
    year: int, cache_dir: Path | None = None, force_refresh: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch GP results, Sprint results, and Qualifying results for a single season."""
    cdir = (cache_dir or (RAW_DIR / "jolpica_cache")) / str(year)

    # 1. Grand Prix Results
    gp_races = _fetch_paginated_races(year, "results", cdir, force_refresh=force_refresh)
    gp_rows = []
    for race in gp_races:
        rnd = int(race["round"])
        race_name = race.get("raceName", f"Round {rnd}")
        date_str = race.get("date", "")
        circuit_id = race.get("Circuit", {}).get("circuitId", "unknown")
        circuit_type = classify_circuit(circuit_id)
        results = race.get("Results", [])
        grid_size = len(results)

        for res in results:
            drv = res.get("Driver", {})
            cons = res.get("Constructor", {})
            full_name = normalize_driver_name(
                f"{drv.get('givenName', '')} {drv.get('familyName', '')}"
            )
            team_raw = cons.get("name", "Unknown")
            team = normalize_team_name(team_raw)

            pos = pd.to_numeric(res.get("position"), errors="coerce")
            pos_text = res.get("positionText", "")
            raw_grid = pd.to_numeric(res.get("grid"), errors="coerce")
            is_pit_start = bool(pd.notna(raw_grid) and raw_grid == 0)
            grid_clean = float(grid_size) if is_pit_start else float(raw_grid) if pd.notna(raw_grid) else float(grid_size)

            points = float(res.get("points", 0.0))
            status = res.get("status", "Finished")
            laps = int(res.get("laps", 0))
            is_dnf, is_mech_dnf = parse_dnf_status(status, pos_text)

            fl_rank = res.get("FastestLap", {}).get("rank")
            got_fastest_lap = str(fl_rank) == "1"

            gp_rows.append(
                {
                    "Year": year,
                    "Round": rnd,
                    "Race": race_name,
                    "Date": date_str,
                    "CircuitId": circuit_id,
                    "CircuitType": circuit_type,
                    "DriverId": drv.get("driverId", ""),
                    "DriverCode": drv.get("code", ""),
                    "Driver": full_name,
                    "TeamRaw": team_raw,
                    "Team": team,
                    "Position": pos,
                    "PositionText": pos_text,
                    "GridPositionRaw": raw_grid,
                    "GridPosition": grid_clean,
                    "IsPitLaneStart": is_pit_start,
                    "Points": points,
                    "Laps": laps,
                    "Status": status,
                    "IsDNF": is_dnf,
                    "IsMechanicalDNF": is_mech_dnf,
                    "FastestLap": got_fastest_lap,
                    "FieldSize": grid_size,
                }
            )
    gp_df = pd.DataFrame(gp_rows)

    # 2. Sprint Results (2021+)
    sprint_rows = []
    if year >= 2021:
        sprint_races = _fetch_paginated_races(year, "sprint", cdir, force_refresh=force_refresh)
        for race in sprint_races:
            rnd = int(race["round"])
            race_name = race.get("raceName", f"Round {rnd}")
            for res in race.get("SprintResults", []):
                drv = res.get("Driver", {})
                cons = res.get("Constructor", {})
                full_name = normalize_driver_name(
                    f"{drv.get('givenName', '')} {drv.get('familyName', '')}"
                )
                team = normalize_team_name(cons.get("name", "Unknown"))
                status = res.get("status", "Finished")
                is_dnf, is_mech_dnf = parse_dnf_status(status, res.get("positionText", ""))
                sprint_rows.append(
                    {
                        "Year": year,
                        "Round": rnd,
                        "Race": race_name,
                        "Driver": full_name,
                        "Team": team,
                        "SprintPosition": pd.to_numeric(res.get("position"), errors="coerce"),
                        "SprintGrid": pd.to_numeric(res.get("grid"), errors="coerce"),
                        "SprintPoints": float(res.get("points", 0.0)),
                        "SprintDNF": is_dnf,
                        "SprintMechanicalDNF": is_mech_dnf,
                    }
                )
    sprint_df = pd.DataFrame(sprint_rows)

    # 3. Qualifying Results (with best lap time & % gap to pole)
    quali_races = _fetch_paginated_races(year, "qualifying", cdir, force_refresh=force_refresh)
    quali_rows = []
    for race in quali_races:
        rnd = int(race["round"])
        race_name = race.get("raceName", f"Round {rnd}")
        q_results = race.get("QualifyingResults", [])
        round_rows = []
        for res in q_results:
            drv = res.get("Driver", {})
            cons = res.get("Constructor", {})
            full_name = normalize_driver_name(
                f"{drv.get('givenName', '')} {drv.get('familyName', '')}"
            )
            team = normalize_team_name(cons.get("name", "Unknown"))
            q1 = parse_lap_time_seconds(res.get("Q1"))
            q2 = parse_lap_time_seconds(res.get("Q2"))
            q3 = parse_lap_time_seconds(res.get("Q3"))
            valid_times = [t for t in (q1, q2, q3) if pd.notna(t) and t > 0]
            best_time = min(valid_times) if valid_times else np.nan
            round_rows.append(
                {
                    "Year": year,
                    "Round": rnd,
                    "Race": race_name,
                    "Driver": full_name,
                    "Team": team,
                    "QualiPosition": pd.to_numeric(res.get("position"), errors="coerce"),
                    "BestQualiTimeSec": best_time,
                }
            )
        if round_rows:
            rdf = pd.DataFrame(round_rows)
            pole_time = rdf["BestQualiTimeSec"].min()
            if pd.notna(pole_time) and pole_time > 0:
                rdf["QualiPctGapToPole"] = ((rdf["BestQualiTimeSec"] - pole_time) / pole_time) * 100.0
                # Clip extreme wet/outlier qualifying gaps (> 7%) so noise doesn't dominate pace ratings
                rdf["QualiPctGapToPole"] = rdf["QualiPctGapToPole"].clip(lower=0.0, upper=7.0)
            else:
                rdf["QualiPctGapToPole"] = np.nan
            quali_rows.extend(rdf.to_dict("records"))

    quali_df = pd.DataFrame(quali_rows)
    return gp_df, sprint_df, quali_df


def fetch_and_merge_seasons(
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch multiple F1 seasons and merge GP, Sprint, and Qualifying data into one clean table."""
    all_gp, all_sprints, all_quali = [], [], []

    for year in range(start_year, end_year + 1):
        print(f"Fetching {year} season (GP + Sprint + Qualifying)...", flush=True)
        gp_df, sprint_df, quali_df = fetch_season_data(year, force_refresh=force_refresh)
        if not gp_df.empty:
            all_gp.append(gp_df)
        if not sprint_df.empty:
            all_sprints.append(sprint_df)
        if not quali_df.empty:
            all_quali.append(quali_df)
        sprint_cnt = sprint_df["Round"].nunique() if not sprint_df.empty else 0
        print(
            f"  -> {year}: {gp_df['Round'].nunique()} GPs ({len(gp_df)} entries), "
            f"{sprint_cnt} Sprints, {len(quali_df)} Quali entries"
        )

    gp_full = pd.concat(all_gp, ignore_index=True)
    sprint_full = pd.concat(all_sprints, ignore_index=True) if all_sprints else pd.DataFrame()
    quali_full = pd.concat(all_quali, ignore_index=True) if all_quali else pd.DataFrame()

    merged = gp_full.copy()

    if not sprint_full.empty:
        sprint_agg = (
            sprint_full.groupby(["Year", "Round", "Driver"], as_index=False)
            .agg(
                SprintPosition=("SprintPosition", "first"),
                SprintPoints=("SprintPoints", "sum"),
                SprintDNF=("SprintDNF", "max"),
            )
        )
        merged = merged.merge(sprint_agg, on=["Year", "Round", "Driver"], how="left")
        # Mark which rounds had a sprint event
        sprint_rounds = sprint_full[["Year", "Round"]].drop_duplicates().assign(HasSprint=True)
        merged = merged.merge(sprint_rounds, on=["Year", "Round"], how="left")
        merged["HasSprint"] = merged["HasSprint"].fillna(False)
        merged["SprintPoints"] = merged["SprintPoints"].fillna(0.0)
        merged["SprintDNF"] = merged["SprintDNF"].fillna(False)
    else:
        merged["HasSprint"] = False
        merged["SprintPosition"] = np.nan
        merged["SprintPoints"] = 0.0
        merged["SprintDNF"] = False

    if not quali_full.empty:
        quali_dedup = (
            quali_full.groupby(["Year", "Round", "Driver"], as_index=False)
            .agg(
                QualiPosition=("QualiPosition", "first"),
                BestQualiTimeSec=("BestQualiTimeSec", "min"),
                QualiPctGapToPole=("QualiPctGapToPole", "min"),
            )
        )
        merged = merged.merge(quali_dedup, on=["Year", "Round", "Driver"], how="left")
    else:
        merged["QualiPosition"] = np.nan
        merged["BestQualiTimeSec"] = np.nan
        merged["QualiPctGapToPole"] = np.nan

    # Fallback: if QualiPosition is missing, approximate from clean GridPosition
    merged["QualiPosition"] = merged["QualiPosition"].fillna(merged["GridPosition"])
    merged["TotalWeekendPoints"] = merged["Points"] + merged["SprintPoints"]
    merged = merged.sort_values(["Year", "Round", "Position"], na_position="last").reset_index(
        drop=True
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "race_results_2018_2026.csv"
    merged.to_csv(out_path, index=False)
    print(f"\nSaved merged multi-season dataset to {out_path} ({len(merged)} rows)")

    # Print verification table for recent champions
    print("\nChampion verification (TotalWeekendPoints):")
    for yr in sorted(merged["Year"].unique())[-4:]:
        top = (
            merged[merged["Year"] == yr]
            .groupby(["Driver", "Team"])["TotalWeekendPoints"]
            .sum()
            .sort_values(ascending=False)
            .head(3)
        )
        summary = ", ".join(f"{d} ({t}): {pts:.0f}" for (d, t), pts in top.items())
        print(f"  {yr}: {summary}")

    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch multi-season F1 results via Jolpica API.")
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    fetch_and_merge_seasons(
        start_year=args.start_year,
        end_year=args.end_year,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()
