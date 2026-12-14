"""Central configuration, F1 scoring rules, team lineages, and 2027 grid."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PREDICTIONS_DIR = DATA_DIR / "predictions"
MODELS_DIR = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / "cache"

DEFAULT_START_YEAR = 2018
DEFAULT_END_YEAR = 2026
FORECAST_YEAR = 2027

# Years with major chassis / power-unit regulation resets
REGULATION_RESET_YEARS = {2022, 2026}

# Official F1 scoring tables (2025+ removed the fastest-lap bonus point)
GP_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
SPRINT_POINTS = [8, 7, 6, 5, 4, 3, 2, 1]

# Map historical constructor names to canonical factory lineages
TEAM_NAME_MAP = {
    "Red Bull": "Red Bull Racing",
    "Red Bull Racing": "Red Bull Racing",
    "Oracle Red Bull Racing": "Red Bull Racing",
    "Mercedes": "Mercedes",
    "Ferrari": "Ferrari",
    "McLaren": "McLaren",
    "Aston Martin": "Aston Martin",
    "Racing Point": "Aston Martin",
    "Force India": "Aston Martin",
    "Alpine": "Alpine",
    "Alpine F1 Team": "Alpine",
    "Renault": "Alpine",
    "Williams": "Williams",
    "RB": "Racing Bulls",
    "RB F1 Team": "Racing Bulls",
    "Visa Cash App RB": "Racing Bulls",
    "Racing Bulls": "Racing Bulls",
    "AlphaTauri": "Racing Bulls",
    "Scuderia AlphaTauri": "Racing Bulls",
    "Toro Rosso": "Racing Bulls",
    "Haas": "Haas",
    "Haas F1 Team": "Haas",
    "Audi": "Audi",
    "Sauber": "Audi",
    "Kick Sauber": "Audi",
    "Stake F1 Team Kick Sauber": "Audi",
    "Alfa Romeo": "Audi",
    "Alfa Romeo Racing": "Audi",
    "Cadillac": "Cadillac",
    "Cadillac F1 Team": "Cadillac",
}

# Normalize driver name variants across Jolpica / FastF1 / accents
DRIVER_NAME_MAP = {
    "Andrea Kimi Antonelli": "Kimi Antonelli",
    "Kimi Antonelli": "Kimi Antonelli",
    "Carlos Sainz Jr.": "Carlos Sainz",
    "Carlos Sainz": "Carlos Sainz",
    "Nico Hülkenberg": "Nico Hulkenberg",
    "Nico Hulkenberg": "Nico Hulkenberg",
    "Sergio Pérez": "Sergio Perez",
    "Sergio Perez": "Sergio Perez",
    "Rafael Câmara": "Rafael Camara",
    "Rafael Chaves Câmara": "Rafael Camara",
    "Rafael Camara": "Rafael Camara",
    "Guanyu Zhou": "Zhou Guanyu",
    "Zhou Guanyu": "Zhou Guanyu",
    "Alex Albon": "Alexander Albon",
    "Alexander Albon": "Alexander Albon",
    "Nyck de Vries": "Nyck De Vries",
    "Nyck De Vries": "Nyck De Vries",
}

# Official / telemetry-grade team color palette (WCAG-tested accents on dark slate)
TEAM_COLORS = {
    "Mercedes": "#27F4D2",
    "Red Bull Racing": "#3671C6",
    "Ferrari": "#E8002D",
    "McLaren": "#FF8000",
    "Aston Martin": "#229971",
    "Alpine": "#00A1E8",
    "Williams": "#64C4FF",
    "Racing Bulls": "#6692FF",
    "Haas": "#B6BABD",
    "Audi": "#F50537",
    "Cadillac": "#D4AF37",
}

# Circuit archetypes for track-specific pace affinity
CIRCUIT_TYPE_MAP = {
    "monaco": "street",
    "baku": "street",
    "marina_bay": "street",
    "jeddah": "street",
    "vegas": "street",
    "miami": "street",
    "albert_park": "street",
    "villeneuve": "street",
    "madring": "street",
    "madrid": "street",
    "monza": "high_speed",
    "spa": "high_speed",
    "silverstone": "high_speed",
    "red_bull_ring": "high_speed",
    "suzuka": "high_speed",
    "losail": "high_speed",
    "hungaroring": "high_downforce",
    "zandvoort": "high_downforce",
    "catalunya": "high_downforce",
    "imola": "high_downforce",
    "rodriguez": "high_downforce",
    "interlagos": "balanced",
    "americas": "balanced",
    "bahrain": "balanced",
    "shanghai": "balanced",
    "yas_marina": "balanced",
}

# Engineering & strategic DNA per circuit (0.0-1.0 normalized physical scales)
# downforce: aero load demand | power: PU/straight-line sensitivity | tyre_deg: Pirelli thermal/abrasion stress
# overtaking_diff: track-position dominance (1.0 = Monaco) | typical_stops: baseline dry pit strategy
DEFAULT_CIRCUIT_PROFILE = {
    "downforce": 0.55,
    "power": 0.55,
    "tyre_deg": 0.55,
    "overtaking_diff": 0.55,
    "typical_stops": 1.5,
    "label": "Balanced",
}

CIRCUIT_PROFILES = {
    "bahrain":        {"downforce": 0.55, "power": 0.72, "tyre_deg": 0.95, "overtaking_diff": 0.35, "typical_stops": 2.0, "label": "High-Deg Traction"},
    "jeddah":         {"downforce": 0.35, "power": 0.88, "tyre_deg": 0.35, "overtaking_diff": 0.50, "typical_stops": 1.0, "label": "High-Speed Street"},
    "albert_park":    {"downforce": 0.60, "power": 0.65, "tyre_deg": 0.55, "overtaking_diff": 0.60, "typical_stops": 1.5, "label": "Fast Street"},
    "suzuka":         {"downforce": 0.85, "power": 0.65, "tyre_deg": 0.88, "overtaking_diff": 0.78, "typical_stops": 2.0, "label": "High-Speed Aero"},
    "shanghai":       {"downforce": 0.62, "power": 0.70, "tyre_deg": 0.78, "overtaking_diff": 0.42, "typical_stops": 2.0, "label": "Front-Limited Technical"},
    "miami":          {"downforce": 0.50, "power": 0.75, "tyre_deg": 0.50, "overtaking_diff": 0.52, "typical_stops": 1.0, "label": "Hybrid Street"},
    "imola":          {"downforce": 0.78, "power": 0.52, "tyre_deg": 0.52, "overtaking_diff": 0.84, "typical_stops": 1.0, "label": "Old-School Narrow"},
    "monaco":         {"downforce": 1.00, "power": 0.12, "tyre_deg": 0.18, "overtaking_diff": 1.00, "typical_stops": 1.0, "label": "Max Downforce Street"},
    "villeneuve":     {"downforce": 0.45, "power": 0.80, "tyre_deg": 0.48, "overtaking_diff": 0.48, "typical_stops": 1.5, "label": "Stop-Go Kerb"},
    "catalunya":      {"downforce": 0.85, "power": 0.55, "tyre_deg": 0.90, "overtaking_diff": 0.68, "typical_stops": 2.0, "label": "Aero Benchmark"},
    "madring":        {"downforce": 0.72, "power": 0.58, "tyre_deg": 0.58, "overtaking_diff": 0.75, "typical_stops": 1.5, "label": "Semi-Street Technical"},
    "madrid":         {"downforce": 0.72, "power": 0.58, "tyre_deg": 0.58, "overtaking_diff": 0.75, "typical_stops": 1.5, "label": "Semi-Street Technical"},
    "red_bull_ring":  {"downforce": 0.48, "power": 0.82, "tyre_deg": 0.68, "overtaking_diff": 0.38, "typical_stops": 2.0, "label": "Short Power / Braking"},
    "silverstone":    {"downforce": 0.72, "power": 0.72, "tyre_deg": 0.88, "overtaking_diff": 0.48, "typical_stops": 2.0, "label": "High-Energy Aero"},
    "hungaroring":    {"downforce": 0.95, "power": 0.25, "tyre_deg": 0.75, "overtaking_diff": 0.86, "typical_stops": 2.0, "label": "High-Downforce Tight"},
    "spa":            {"downforce": 0.40, "power": 0.92, "tyre_deg": 0.72, "overtaking_diff": 0.28, "typical_stops": 2.0, "label": "Low-Drag Power"},
    "zandvoort":      {"downforce": 0.90, "power": 0.38, "tyre_deg": 0.76, "overtaking_diff": 0.84, "typical_stops": 2.0, "label": "Banked High-Downforce"},
    "monza":          {"downforce": 0.12, "power": 1.00, "tyre_deg": 0.35, "overtaking_diff": 0.35, "typical_stops": 1.0, "label": "Temple of Speed"},
    "baku":           {"downforce": 0.32, "power": 0.90, "tyre_deg": 0.42, "overtaking_diff": 0.45, "typical_stops": 1.0, "label": "Slipstream Street"},
    "marina_bay":     {"downforce": 0.92, "power": 0.32, "tyre_deg": 0.62, "overtaking_diff": 0.88, "typical_stops": 1.5, "label": "Night Street Attrition"},
    "americas":       {"downforce": 0.70, "power": 0.65, "tyre_deg": 0.82, "overtaking_diff": 0.45, "typical_stops": 2.0, "label": "All-Rounder Bumpy"},
    "rodriguez":      {"downforce": 0.88, "power": 0.60, "tyre_deg": 0.55, "overtaking_diff": 0.55, "typical_stops": 1.0, "label": "High-Altitude Cooling"},
    "interlagos":     {"downforce": 0.65, "power": 0.70, "tyre_deg": 0.76, "overtaking_diff": 0.32, "typical_stops": 2.0, "label": "Overtaking Classic"},
    "vegas":          {"downforce": 0.18, "power": 0.95, "tyre_deg": 0.40, "overtaking_diff": 0.25, "typical_stops": 1.5, "label": "Cold Low-Drag Street"},
    "losail":         {"downforce": 0.78, "power": 0.68, "tyre_deg": 0.92, "overtaking_diff": 0.55, "typical_stops": 2.0, "label": "High-Load Sustained"},
    "yas_marina":     {"downforce": 0.62, "power": 0.68, "tyre_deg": 0.60, "overtaking_diff": 0.52, "typical_stops": 1.5, "label": "Balanced Finale"},
    "sochi":          {"downforce": 0.55, "power": 0.72, "tyre_deg": 0.40, "overtaking_diff": 0.60, "typical_stops": 1.0, "label": "Smooth Street"},
    "ricard":         {"downforce": 0.60, "power": 0.72, "tyre_deg": 0.75, "overtaking_diff": 0.48, "typical_stops": 1.5, "label": "High-Speed Flat"},
    "portimao":       {"downforce": 0.68, "power": 0.60, "tyre_deg": 0.65, "overtaking_diff": 0.45, "typical_stops": 1.5, "label": "Low-Grip Undulating"},
    "istanbul":       {"downforce": 0.78, "power": 0.62, "tyre_deg": 0.75, "overtaking_diff": 0.48, "typical_stops": 2.0, "label": "High-Lateral Load"},
    "hockenheimring": {"downforce": 0.58, "power": 0.72, "tyre_deg": 0.65, "overtaking_diff": 0.45, "typical_stops": 2.0, "label": "Balanced Classic"},
    "nurburgring":    {"downforce": 0.70, "power": 0.60, "tyre_deg": 0.68, "overtaking_diff": 0.58, "typical_stops": 2.0, "label": "Cool Technical"},
    "mugello":        {"downforce": 0.80, "power": 0.68, "tyre_deg": 0.85, "overtaking_diff": 0.65, "typical_stops": 2.0, "label": "High-Speed Flowing"},
    "sepang":         {"downforce": 0.70, "power": 0.72, "tyre_deg": 0.88, "overtaking_diff": 0.42, "typical_stops": 2.0, "label": "Tropical High-Deg"},
}


def get_regulation_era(year: int) -> str:
    """Return technical regulation era key for era-scoped car characteristic tracking."""
    if year >= 2026:
        return "2026_active_aero"
    if year >= 2022:
        return "2022_ground_effect"
    return "2018_hybrid_aero"


def get_circuit_profile(circuit_id: str) -> dict:
    """Return physical circuit engineering profile (downforce, power, tyre_deg, overtaking_diff, stops)."""
    key = str(circuit_id or "").lower().strip()
    return dict(CIRCUIT_PROFILES.get(key, DEFAULT_CIRCUIT_PROFILE))

# Confirmed 2027 Formula 1 Driver & Constructor Lineup (11 teams, 22 drivers)
GRID_2027 = [
    {"Driver": "Kimi Antonelli", "Team": "Mercedes"},
    {"Driver": "George Russell", "Team": "Mercedes"},
    {"Driver": "Max Verstappen", "Team": "Red Bull Racing"},
    {"Driver": "Isack Hadjar", "Team": "Red Bull Racing"},
    {"Driver": "Charles Leclerc", "Team": "Ferrari"},
    {"Driver": "Lewis Hamilton", "Team": "Ferrari"},
    {"Driver": "Lando Norris", "Team": "McLaren"},
    {"Driver": "Oscar Piastri", "Team": "McLaren"},
    {"Driver": "Fernando Alonso", "Team": "Aston Martin"},
    {"Driver": "Lance Stroll", "Team": "Aston Martin"},
    {"Driver": "Pierre Gasly", "Team": "Alpine"},
    {"Driver": "Franco Colapinto", "Team": "Alpine"},
    {"Driver": "Carlos Sainz", "Team": "Williams"},
    {"Driver": "Alexander Albon", "Team": "Williams"},
    {"Driver": "Liam Lawson", "Team": "Racing Bulls"},
    {"Driver": "Arvid Lindblad", "Team": "Racing Bulls"},
    {"Driver": "Oliver Bearman", "Team": "Haas"},
    {"Driver": "Rafael Camara", "Team": "Haas"},
    {"Driver": "Nico Hulkenberg", "Team": "Audi"},
    {"Driver": "Gabriel Bortoleto", "Team": "Audi"},
    {"Driver": "Sergio Perez", "Team": "Cadillac"},
    {"Driver": "Valtteri Bottas", "Team": "Cadillac"},
]

# Confirmed 2027 Calendar (24 Grands Prix, 10 Sprint weekends)
CALENDAR_2027 = [
    {"Round": 1, "Race": "Bahrain Grand Prix", "CircuitId": "bahrain", "HasSprint": True},
    {"Round": 2, "Race": "Saudi Arabian Grand Prix", "CircuitId": "jeddah", "HasSprint": False},
    {"Round": 3, "Race": "Australian Grand Prix", "CircuitId": "albert_park", "HasSprint": True},
    {"Round": 4, "Race": "Japanese Grand Prix", "CircuitId": "suzuka", "HasSprint": True},
    {"Round": 5, "Race": "Chinese Grand Prix", "CircuitId": "shanghai", "HasSprint": False},
    {"Round": 6, "Race": "Miami Grand Prix", "CircuitId": "miami", "HasSprint": False},
    {"Round": 7, "Race": "Canadian Grand Prix", "CircuitId": "villeneuve", "HasSprint": True},
    {"Round": 8, "Race": "Monaco Grand Prix", "CircuitId": "monaco", "HasSprint": True},
    {"Round": 9, "Race": "Spanish Grand Prix", "CircuitId": "madring", "HasSprint": False},
    {"Round": 10, "Race": "Austrian Grand Prix", "CircuitId": "red_bull_ring", "HasSprint": False},
    {"Round": 11, "Race": "British Grand Prix", "CircuitId": "silverstone", "HasSprint": True},
    {"Round": 12, "Race": "Belgian Grand Prix", "CircuitId": "spa", "HasSprint": False},
    {"Round": 13, "Race": "Hungarian Grand Prix", "CircuitId": "hungaroring", "HasSprint": False},
    {"Round": 14, "Race": "Dutch Grand Prix", "CircuitId": "zandvoort", "HasSprint": False},
    {"Round": 15, "Race": "Italian Grand Prix", "CircuitId": "monza", "HasSprint": True},
    {"Round": 16, "Race": "Azerbaijan Grand Prix", "CircuitId": "baku", "HasSprint": False},
    {"Round": 17, "Race": "Singapore Grand Prix", "CircuitId": "marina_bay", "HasSprint": False},
    {"Round": 18, "Race": "United States Grand Prix", "CircuitId": "americas", "HasSprint": False},
    {"Round": 19, "Race": "Mexico City Grand Prix", "CircuitId": "rodriguez", "HasSprint": False},
    {"Round": 20, "Race": "Sao Paulo Grand Prix", "CircuitId": "interlagos", "HasSprint": True},
    {"Round": 21, "Race": "Las Vegas Grand Prix", "CircuitId": "vegas", "HasSprint": False},
    {"Round": 22, "Race": "Qatar Grand Prix", "CircuitId": "losail", "HasSprint": True},
    {"Round": 23, "Race": "Emilia Romagna / European GP", "CircuitId": "imola", "HasSprint": False},
    {"Round": 24, "Race": "Abu Dhabi Grand Prix", "CircuitId": "yas_marina", "HasSprint": True},
]


def normalize_team_name(name: str) -> str:
    """Normalize constructor names across rebrands to a canonical factory lineage."""
    if not isinstance(name, str) or not name.strip():
        return "Unknown"
    cleaned = name.strip()
    return TEAM_NAME_MAP.get(cleaned, cleaned)


def normalize_driver_name(name: str) -> str:
    """Normalize driver names across data sources and accent variations."""
    if not isinstance(name, str) or not name.strip():
        return "Unknown"
    cleaned = " ".join(name.strip().split())
    return DRIVER_NAME_MAP.get(cleaned, cleaned)


def classify_circuit(circuit_id: str) -> str:
    """Map circuit identifier to a track archetype."""
    if not isinstance(circuit_id, str):
        return "balanced"
    return CIRCUIT_TYPE_MAP.get(circuit_id.lower().strip(), "balanced")


def parse_dnf_status(status: str, position_text: str | None = None) -> tuple[bool, bool]:
    """
    Accurately classify whether a driver DNF'd and whether it was a mechanical failure.

    Returns:
        (is_dnf, is_mechanical_dnf)
    """
    status_str = str(status or "").strip()
    status_lower = status_str.lower()
    pos_text = str(position_text or "").strip().upper()

    finished_markers = ("finished", "lapped", "+")
    if status_lower.startswith(finished_markers) or "lap" in status_lower:
        return False, False

    if pos_text in {"R", "D", "E", "W", "F", "N"}:
        is_dnf = True
    elif status_str == "" or status_lower == "nan":
        is_dnf = False
    else:
        is_dnf = True

    if not is_dnf:
        return False, False

    incident_keywords = (
        "accident",
        "collision",
        "spun",
        "crash",
        "damage",
        "puncture",
        "disqualified",
        "withdrew",
        "illness",
        "debris",
    )
    is_incident = any(k in status_lower for k in incident_keywords)
    is_mechanical = not is_incident
    return True, is_mechanical
