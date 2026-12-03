"""Source adapters map their formats onto the internal game format."""

from app.sources import BallDontLieSource, NbaApiSource


def test_nba_api_parse_keeps_regular_and_playoff_games():
    base = {'gameDateEst': '2026-11-20T00:00:00Z', 'gameDateTimeUTC': '2026-11-21T00:30:00Z',
            'homeTeam_teamId': 1610612743, 'awayTeam_teamId': 1610612745,
            'homeTeam_teamTricode': 'DEN', 'awayTeam_teamTricode': 'HOU',
            'homeTeam_teamCity': 'Denver', 'awayTeam_teamCity': 'Houston',
            'homeTeam_teamName': 'Nuggets', 'awayTeam_teamName': 'Rockets',
            'homeTeam_score': 133, 'awayTeam_score': 124}
    records = [dict(base, gameId='0022600050', gameStatus=3),
               dict(base, gameId='0012600009', gameStatus=3),     # preseason: dropped
               dict(base, gameId='0062600001', gameStatus=1),     # Cup final: dropped
               dict(base, gameId='0042600101', gameStatus=1, homeTeam_score=0, awayTeam_score=0)]
    games, teams = NbaApiSource.parse(records, 2026)
    assert [g['game_id'] for g in games] == ['0022600050', '0042600101']
    final, playoff = games
    assert final['status'] == 'final' and final['home_pts'] == 133 and final['game_date'] == '2026-11-20'
    assert playoff['is_playoffs'] == 1 and playoff['status'] == 'scheduled' and playoff['home_pts'] is None
    assert {t['abbr'] for t in teams} == {'DEN', 'HOU'}


def test_balldontlie_parse_maps_to_nba_ids():
    src = BallDontLieSource('key', known_games={('2026-11-20', 1610612743, 1610612745): '0022600050'},
                            team_ids_by_abbr={'DEN': 1610612743, 'HOU': 1610612745, 'BOS': 1610612738})
    records = [
        {'id': 1, 'date': '2026-11-20', 'season': 2026, 'status': 'Final', 'period': 4, 'postseason': False,
         'home_team_score': 133, 'visitor_team_score': 124, 'datetime': '2026-11-21T00:30:00.000Z',
         'home_team': {'abbreviation': 'DEN'}, 'visitor_team': {'abbreviation': 'HOU'}},
        {'id': 2, 'date': '2026-11-22', 'season': 2026, 'status': '2026-11-23T00:30:00Z', 'period': 0,
         'postseason': False, 'home_team_score': 0, 'visitor_team_score': 0, 'datetime': None,
         'home_team': {'abbreviation': 'BOS'}, 'visitor_team': {'abbreviation': 'DEN'}},
    ]
    games, _ = src.parse(records)
    assert games[0]['game_id'] == '0022600050' and games[0]['status'] == 'final'
    assert games[0]['home_pts'] == 133 and games[0]['source'] == 'balldontlie'
    assert games[1]['game_id'] == 'BDL2' and games[1]['status'] == 'scheduled' and games[1]['home_pts'] is None


def _bdl_game(gid, day, home, away, **extra):
    team = {'DEN': ('Denver', 'Nuggets'), 'HOU': ('Houston', 'Rockets'), 'BOS': ('Boston', 'Celtics')}
    return dict({'id': gid, 'date': day, 'season': 2024, 'status': 'Final', 'status_state': 'final',
                 'period': 4, 'postseason': False, 'postponed': False, 'ist_stage': None,
                 'home_team_score': 110, 'visitor_team_score': 100, 'datetime': f'{day}T00:30:00.000Z',
                 'home_team': {'abbreviation': home, 'city': team[home][0], 'name': team[home][1]},
                 'visitor_team': {'abbreviation': away, 'city': team[away][0], 'name': team[away][1]}},
                **extra)


class _Resp:
    def __init__(self, body, code=200):
        self.body, self.status_code = body, code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f'HTTP {self.status_code}')

    def json(self):
        return self.body


def test_balldontlie_fetch_season_pages_and_filters(monkeypatch):
    pages = {
        None: {'data': [_bdl_game(1, '2024-11-01', 'DEN', 'HOU'),
                        _bdl_game(2, '2024-12-17', 'BOS', 'DEN', ist_stage='Championship')],
               'meta': {'next_cursor': 2}},
        2: {'data': [_bdl_game(3, '2025-04-15', 'HOU', 'BOS', postseason=True),      # play-in
                     _bdl_game(4, '2025-04-20', 'DEN', 'BOS', postseason=True)],
            'meta': {}},
    }
    calls = []

    def fake_get(url, params, timeout, headers):
        calls.append((dict(params), headers))
        if len(calls) == 1:
            return _Resp({}, 429)                       # rate limited once, then retried
        if params.get('season_type') == 'playin':
            return _Resp({'data': [{'id': 3}], 'meta': {}})
        return _Resp(pages[params.get('cursor')])

    monkeypatch.setattr('app.sources.requests.get', fake_get)
    src = BallDontLieSource('secret', team_ids_by_abbr={'DEN': 1610612743, 'HOU': 1610612745,
                                                        'BOS': 1610612738}, min_interval=0)
    games, teams = src.fetch_season(2024)
    assert [g['game_id'] for g in games] == ['BDL1', 'BDL4']   # Cup final and play-in dropped
    assert games[1]['is_playoffs'] == 1 and games[0]['home_pts'] == 110
    assert {t['name'] for t in teams} == {'Nuggets', 'Rockets', 'Celtics'}
    assert all(p['seasons[]'] == 2024 and p['per_page'] == 100 for p, _ in calls)
    assert all(h == {'Authorization': 'secret'} for _, h in calls)
    assert len(calls) == 4                               # 429 + 2 pages + play-in list


def test_balldontlie_needs_key():
    import pytest
    from app.sources import SourceError
    with pytest.raises(SourceError):
        BallDontLieSource('').fetch_season(2024)


def test_backfill_falls_back_to_balldontlie_then_merges(client, monkeypatch):
    """nba_api fails from 2024-25 on: those seasons come from balldontlie under
    BDL ids; when nba_api returns, the BDL rows become NBA rows and keep their feedback."""
    from app import config, db, refresh
    from conftest import FAKE, FakeSource
    from app.sources import SourceError

    class FailsFrom2024(FakeSource):
        def fetch_season(self, season):
            if season >= 2024:
                raise SourceError('nba_api: blocked')
            return FAKE.fetch_season(season)

    class FakeBackup:
        name = 'balldontlie'

        def fetch_season(self, season):
            games, teams = FAKE.fetch_season(season)
            return [dict(g, game_id='BDL' + g['game_id'], source='balldontlie') for g in games], teams

    with db.session(write=True) as conn:
        conn.execute('DELETE FROM games WHERE season = 2024')
        n_2024 = None
    monkeypatch.setattr(refresh, 'primary', FailsFrom2024())
    monkeypatch.setattr(refresh, 'make_backup', lambda conn: FakeBackup())
    added = refresh.backfill()
    assert set(added) == set(range(config.BACKFILL_FROM_SEASON, config.season_of(refresh.store.today_et()) + 1))
    with db.session() as conn:
        n_2024 = conn.execute("SELECT COUNT(*) FROM games WHERE season = 2024 AND game_id LIKE 'BDL%'").fetchone()[0]
        later = conn.execute("SELECT COUNT(*) FROM games WHERE season > 2024 AND game_id LIKE 'BDL%'").fetchone()[0]
        assert db.get_meta(conn, 'last_refresh_source') == 'balldontlie+nba_api'
        bdl = conn.execute("SELECT game_id FROM games WHERE game_id LIKE 'BDL%' LIMIT 1").fetchone()[0]
    assert n_2024 > 1000 and later == 0        # later seasons already had NBA ids: merged at once
    with db.session(write=True) as conn:
        conn.execute("INSERT INTO feedback (game_id, winner, is_label, created_at) VALUES (?, 'home', 1, ?)",
                     (bdl, db.now_iso()))

    monkeypatch.setattr(refresh, 'primary', FAKE)          # NBA.com is back
    refresh.backfill()
    with db.session() as conn:
        assert conn.execute("SELECT COUNT(*) FROM games WHERE game_id LIKE 'BDL%'").fetchone()[0] == 0
        assert conn.execute('SELECT COUNT(*) FROM games WHERE season = 2024').fetchone()[0] == n_2024
        moved = conn.execute('SELECT game_id FROM feedback WHERE game_id = ?', (bdl[3:],)).fetchall()
    assert len(moved) == 1


def test_recent_window_reaches_back_to_unfinished_games():
    from datetime import date
    from app.sources import recent_window
    today = date(2026, 11, 27)
    assert recent_window(today) == (date(2026, 11, 24), date(2026, 12, 4))
    assert recent_window(today, date(2026, 11, 23))[0] == date(2026, 11, 23)      # missed result
    assert recent_window(today, date(2026, 11, 26))[0] == date(2026, 11, 24)      # never later than 3 days
    assert recent_window(today, date(2026, 9, 1))[0] == date(2026, 10, 28)        # at most 30 days back
