"""Settings, read from environment variables (and an optional .env file)."""

import os
import re
from datetime import date
from pathlib import Path

PHASE_DIR = Path(__file__).resolve().parents[2]          # Phase V/


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader: KEY=VALUE lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(PHASE_DIR / '.env')


def parse_duration(text: str) -> float:
    """'365d', '12h', '10m', '30s' or a plain number of seconds -> seconds."""
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([dhms]?)\s*', str(text))
    if not match:
        raise ValueError(f'bad duration: {text!r}')
    value, unit = float(match.group(1)), match.group(2) or 's'
    return value * {'d': 86400, 'h': 3600, 'm': 60, 's': 1}[unit]


DATA_DIR = Path(os.getenv('NBA_DATA_DIR', PHASE_DIR / 'data'))
DB_PATH = Path(os.getenv('NBA_DB_PATH', DATA_DIR / 'nba.sqlite'))
MODELS_DIR = Path(os.getenv('NBA_MODELS_DIR', DATA_DIR / 'models'))
SEED_CSV = Path(os.getenv('NBA_SEED_CSV', DATA_DIR / 'seed' / 'history_games.csv'))
CLIENT_DIR = Path(os.getenv('NBA_CLIENT_DIR', PHASE_DIR / 'client'))

REFRESH_WINDOW_S = parse_duration(os.getenv('REFRESH_WINDOW', '15m'))
RETRAIN_INTERVAL_S = parse_duration(os.getenv('RETRAIN_INTERVAL', '365d'))
RETRAIN_CHECK_S = parse_duration(os.getenv('RETRAIN_CHECK_EVERY', '1m'))
PROMOTION_TOLERANCE = float(os.getenv('PROMOTION_TOLERANCE', '0.002'))
ADMIN_TOKEN = os.getenv('ADMIN_TOKEN', '')
BALLDONTLIE_API_KEY = os.getenv('BALLDONTLIE_API_KEY', '')

# First season fetched from the live source (the Kaggle seed ends with 2022-23)
BACKFILL_FROM_SEASON = int(os.getenv('BACKFILL_FROM_SEASON', '2023'))
TRAIN_FROM_SEASON = 2010
DECAY = 0.8
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
CV_FOLDS = 5
SEED = 42

# Turn off network access and background jobs (tests)
OFFLINE = os.getenv('NBA_OFFLINE', '0') == '1'
START_SCHEDULER = os.getenv('NBA_SCHEDULER', '1') == '1'


def season_of(day: date) -> int:
    """NBA season start year: games from August onward belong to the new season."""
    return day.year if day.month >= 8 else day.year - 1


def season_label(season: int) -> str:
    return f'{season}-{(season + 1) % 100:02d}'
