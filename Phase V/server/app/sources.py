"""
Data source adapters. Both map onto one internal game format:

    {game_id, game_date, tipoff_utc, season, is_playoffs, home_id, away_id,
     home_pts, away_pts, status, source}

plus team rows {team_id, abbr, city, name}. Only regular-season (game id prefix
002) and playoff (004) games are kept, as in the training data: preseason,
All-Star, play-in and NBA Cup final games are dropped.
"""

import time
from datetime import date, timedelta

import requests

from . import config

KEEP_PREFIXES = ('002', '004')
STATUS = {1: 'scheduled', 2: 'live', 3: 'final'}


class SourceError(RuntimeError):
    pass


class NbaApiSource:
    """stats.nba.com through the nba_api package (no key). One call per season."""

    name = 'nba_api'

    def __init__(self, timeout=30, attempts=2, pause=5.0):
        self.timeout, self.attempts, self.pause = timeout, attempts, pause

    def fetch_season(self, season: int):
        from nba_api.stats.endpoints import scheduleleaguev2
        error = None
        for attempt in range(self.attempts):
            if attempt:
                time.sleep(self.pause * attempt)
            try:
                frame = scheduleleaguev2.ScheduleLeagueV2(
                    season=config.season_label(season), league_id='00',
                    timeout=self.timeout).get_data_frames()[0]
                return self.parse(frame.to_dict('records'), season)
            except Exception as exc:      # network errors, 403s, timeouts, bad JSON
                error = exc
        raise SourceError(f'nba_api: {type(error).__name__}: {error}') from error

    @staticmethod
    def parse(records, season):
        games, teams = [], {}
        for r in records:
            gid = str(r['gameId'])
            if not gid.startswith(KEEP_PREFIXES):
                continue
            status = STATUS.get(int(r['gameStatus']), 'scheduled')
            final = status == 'final'
            games.append({
                'game_id': gid,
                'game_date': str(r['gameDateEst'])[:10],
                'tipoff_utc': r.get('gameDateTimeUTC') or None,
                'season': season,
                'is_playoffs': int(gid.startswith('004')),
                'home_id': int(r['homeTeam_teamId']),
                'away_id': int(r['awayTeam_teamId']),
                'home_pts': int(r['homeTeam_score']) if final else None,
                'away_pts': int(r['awayTeam_score']) if final else None,
                'status': status,
                'source': 'nba_api',
            })
            for side in ('homeTeam', 'awayTeam'):
                tid = int(r[f'{side}_teamId'])
                teams[tid] = {'team_id': tid, 'abbr': r[f'{side}_teamTricode'],
                              'city': r[f'{side}_teamCity'], 'name': r[f'{side}_teamName']}
        return games, list(teams.values())


class BallDontLieSource:
    """
    Backup: the BALLDONTLIE API (free key, 5 requests a minute). It has its own
    team and game ids, so teams are matched by abbreviation and games by
    (date, home, away) to NBA ids already stored; other games get 'BDL<id>'.
    When NBA.com later returns the same game, db.upsert_games swaps the BDL row
    for the NBA one.

    Kept as in the training data: regular-season and playoff games. Dropped:
    play-in games (fetched separately with season_type=playin) and the NBA Cup
    championship game (ist_stage, flagged from 2025-26 on).
    """

    name = 'balldontlie'
    URL = 'https://api.balldontlie.io/v1/games'

    def __init__(self, api_key, known_games=None, team_ids_by_abbr=None, timeout=20,
                 min_interval=12.5, max_429_retries=3):
        self.api_key = api_key
        self.known_games = known_games or {}          # (date, home_id, away_id) -> game_id
        self.team_ids = team_ids_by_abbr or {}        # abbr -> NBA team id
        self.timeout = timeout
        self.min_interval = min_interval              # 60 s / 5 requests, with a margin
        self.max_429_retries = max_429_retries
        self._last = 0.0

    def _get(self, params):
        """One request, spaced to the rate limit; waits a minute and retries on 429."""
        if not self.api_key:
            raise SourceError('balldontlie: no API key configured (BALLDONTLIE_API_KEY)')
        for attempt in range(self.max_429_retries + 1):
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                resp = requests.get(self.URL, params=params, timeout=self.timeout,
                                    headers={'Authorization': self.api_key})
                if resp.status_code == 429 and attempt < self.max_429_retries:
                    time.sleep(60 if self.min_interval else 0)
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                raise SourceError(f'balldontlie: {type(exc).__name__}: {exc}') from exc
        raise SourceError('balldontlie: rate limited')

    def _pages(self, params, max_pages):
        records, cursor = [], None
        for _ in range(max_pages):
            query = dict(params, per_page=100)
            if cursor:
                query['cursor'] = cursor
            body = self._get(query)
            records.extend(body.get('data', []))
            cursor = (body.get('meta') or {}).get('next_cursor')
            if not cursor:
                break
        return records

    def fetch_window(self, start: date, end: date):
        records = self._pages({'start_date': start.isoformat(), 'end_date': end.isoformat()}, 10)
        return self.parse(records)

    def fetch_season(self, season: int):
        """A whole season: about 14 pages, so roughly 3 minutes at the free rate."""
        records = self._pages({'seasons[]': season}, 40)
        playin = {r['id'] for r in self._pages({'seasons[]': season, 'season_type': 'playin'}, 2)}
        return self.parse([r for r in records if r['id'] not in playin])

    @staticmethod
    def _status(r):
        state = str(r.get('status_state') or '').lower()
        if state:
            return {'final': 'final', 'in_progress': 'live'}.get(state, 'scheduled')
        if str(r.get('status', '')).lower().startswith('final'):
            return 'final'
        return 'live' if int(r.get('period') or 0) > 0 else 'scheduled'

    def parse(self, records):
        games, teams = [], {}
        for r in records:
            if str(r.get('ist_stage') or '').lower() == 'championship' or r.get('postponed'):
                continue
            home, away = r['home_team'], r['visitor_team']
            hid, aid = self.team_ids.get(home['abbreviation']), self.team_ids.get(away['abbreviation'])
            if hid is None or aid is None:
                continue
            day = str(r['date'])[:10]
            status = self._status(r)
            final = status == 'final'
            games.append({
                'game_id': self.known_games.get((day, hid, aid), f"BDL{r['id']}"),
                'game_date': day,
                'tipoff_utc': r.get('datetime'),
                'season': int(r['season']),
                'is_playoffs': int(bool(r.get('postseason'))),
                'home_id': hid, 'away_id': aid,
                'home_pts': int(r['home_team_score']) if final else None,
                'away_pts': int(r['visitor_team_score']) if final else None,
                'status': status,
                'source': 'balldontlie',
            })
            for tid, t in ((hid, home), (aid, away)):
                if t.get('city') and t.get('name'):
                    teams[tid] = {'team_id': tid, 'abbr': t['abbreviation'],
                                  'city': t['city'], 'name': t['name']}
        return games, list(teams.values())


def recent_window(today: date, oldest_open: date | None = None):
    """
    Dates the backup fetches: from the last 3 days (late results), or from the
    oldest past game still without a result if that is earlier (at most 30
    days back), to 7 days ahead. Without this, a game whose result arrives
    while nobody uses the app would stay 'scheduled' forever.
    """
    start = today - timedelta(days=3)
    if oldest_open is not None:
        start = max(min(start, oldest_open), today - timedelta(days=30))
    return start, today + timedelta(days=7)
