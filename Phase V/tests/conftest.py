"""
Test set-up: a temporary database and model folder, a shortened history
(2012-13 to 2022-23 from the seed) and a fake data source that produces
synthetic seasons 2023-24 to the current one, so no test touches the network.
"""

import os
import random
import sys
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

PHASE_DIR = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix='nba-tests-'))

seed = pd.read_csv(PHASE_DIR / 'data' / 'seed' / 'history_games.csv', dtype={'game_id': str})
seed[seed['season'] >= 2012].to_csv(TMP / 'seed.csv', index=False)

os.environ.update({
    'NBA_OFFLINE': '1',
    'NBA_SCHEDULER': '0',
    'NBA_DB_PATH': str(TMP / 'test.sqlite'),
    'NBA_MODELS_DIR': str(TMP / 'models'),
    'NBA_SEED_CSV': str(TMP / 'seed.csv'),
    'ADMIN_TOKEN': 'test-token',
    'BALLDONTLIE_API_KEY': '',
})
sys.path.insert(0, str(PHASE_DIR / 'server'))

from app import config, refresh, store  # noqa: E402
from app.sources import SourceError  # noqa: E402

TEAMS = sorted(set(seed.loc[seed['season'] == 2022, 'home_id']))
ABBR = (seed[seed['season'] == 2022].groupby('home_id')['home_abbr'].last()).to_dict()


class FakeSource:
    """Synthetic schedule: 6 games a day; past games final, later ones scheduled."""

    name = 'nba_api'

    def __init__(self):
        self.fail = False
        self.calls = 0

    def fetch_season(self, season):
        self.calls += 1
        if self.fail:
            raise SourceError('fake source down')
        rng = random.Random(season)
        today = store.today_et()
        start = date(season, 10, 22)
        end = min(date(season + 1, 4, 12), today + timedelta(days=7))
        games, n = [], 0
        day = start
        while day <= end:
            teams = TEAMS[:]
            rng.shuffle(teams)
            for i in range(6):
                n += 1
                home, away = teams[2 * i], teams[2 * i + 1]
                if day < today:
                    status = 'final'
                elif day == today and i == 0:
                    status = 'live'               # tipped off already
                else:
                    status = 'scheduled'
                tip = datetime.combine(day, time(23, 30), tzinfo=timezone.utc)
                if day == today and i == 0:
                    tip = datetime.now(timezone.utc) - timedelta(hours=1)
                hp, ap = rng.randint(90, 130), rng.randint(90, 130)
                if hp == ap:
                    hp += 1
                games.append({
                    'game_id': f'002{season % 100:02d}{n:05d}', 'game_date': day.isoformat(),
                    'tipoff_utc': tip.isoformat().replace('+00:00', 'Z'), 'season': season,
                    'is_playoffs': 0, 'home_id': int(home), 'away_id': int(away),
                    'home_pts': hp if status == 'final' else None,
                    'away_pts': ap if status == 'final' else None,
                    'status': status, 'source': 'nba_api'})
            day += timedelta(days=1)
        teams = [{'team_id': int(t), 'abbr': ABBR[t], 'city': f'City {ABBR[t]}', 'name': f'Team {ABBR[t]}'}
                 for t in TEAMS]
        return games, teams


FAKE = FakeSource()
refresh.primary = FAKE


@pytest.fixture(scope='session')
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture
def fake_source():
    FAKE.fail = False
    yield FAKE
    FAKE.fail = False
