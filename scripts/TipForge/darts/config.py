"""Configuration for DartConnect scrapers and data storage."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
DEFAULT_DB_PATH: Path = RAW_DATA_DIR / "dartconnect_test.db"
FULL_DB_PATH: Path = RAW_DATA_DIR / "dartconnect_full.db"

DARTCONNECT_CATEGORIES: tuple[str, ...] = ("pdc", "wdf", "wsdt", "dartconnect")
FULL_COLLECTION_YEARS: list[int] = [2022, 2023, 2024, 2025]

TV_BASE_URL: str = "https://tv.dartconnect.com"
RECAP_BASE_URL: str = "https://recap.dartconnect.com"
ODDSPORTAL_BASE_URL: str = "https://www.oddsportal.com"

# Rate-limiting and HTTP client settings (safe concurrency behind Cloudflare)
MAX_CONCURRENCY: int = 6
JITTER_MIN_SECONDS: float = 0.05
JITTER_MAX_SECONDS: float = 0.20
REQUEST_TIMEOUT_SECONDS: float = 20.0
MAX_RETRIES: int = 3
RETRY_BACKOFF_SECONDS: float = 1.0

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def ensure_directories() -> None:
    """Create raw and processed data directories if they do not exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
