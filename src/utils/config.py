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
    {"Round": 9, "Race": "Spanish Grand Prix", "CircuitId": "madrid", "HasSprint": False},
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
