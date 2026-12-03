"""
Data ingestion: the one-time back-fill and the on-demand refresh.

Refresh runs at most once per window (15 minutes): a request that finds the
data older than that takes a lock and fetches the current season from nba_api,
falling back to balldontlie. Requests that arrive meanwhile are answered from
the current data. If both sources fail the last good data is served and
marked stale.
"""

import logging
import threading
import time
from datetime import date, datetime, timezone

import pandas as pd

from . import config, db, store
from .sources import BallDontLieSource, NbaApiSource, SourceError, recent_window

log = logging.getLogger('nba.refresh')

_lock = threading.Lock()
RETRY_AFTER_FAILURE_S = 120

# Replaceable in tests
primary = NbaApiSource()


def make_backup(conn):
    known = {(r['game_date'], r['home_id'], r['away_id']): r['game_id'] for r in conn.execute(
        'SELECT game_id, game_date, home_id, away_id FROM games WHERE season >= ?',
        (config.BACKFILL_FROM_SEASON,))}
    # the 30 current franchises only (old teams share abbreviations, e.g. WAS)
    abbrs = {r['abbr']: r['team_id'] for r in conn.execute(
        'SELECT team_id, abbr FROM teams WHERE team_id BETWEEN 1610612737 AND 1610612766')}
    return BallDontLieSource(config.BALLDONTLIE_API_KEY, known, abbrs)


def load_seed(conn) -> int:
    """Historical games (1946-47 to 2022-23) from the seed CSV."""
    seed = pd.read_csv(config.SEED_CSV, dtype={'game_id': str})
    stamp = db.now_iso()
    conn.executemany(
        'INSERT OR IGNORE INTO games (game_id, game_date, tipoff_utc, season, is_playoffs, home_id, '
        "away_id, home_pts, away_pts, status, source, updated_at) VALUES (?,?,NULL,?,?,?,?,?,?,'final','seed',?)",
        [(r.game_id, r.game_date, int(r.season), int(r.is_playoffs), int(r.home_id), int(r.away_id),
          int(r.home_pts), int(r.away_pts), stamp) for r in seed.itertuples(index=False)])
    latest = (pd.concat([seed[['game_date', 'home_id', 'home_abbr']].rename(
                  columns={'home_id': 'team_id', 'home_abbr': 'abbr'}),
              seed[['game_date', 'away_id', 'away_abbr']].rename(
                  columns={'away_id': 'team_id', 'away_abbr': 'abbr'})])
              .sort_values('game_date').groupby('team_id')['abbr'].last())
    conn.executemany('INSERT OR IGNORE INTO teams (team_id, abbr) VALUES (?, ?)',
                     [(int(t), a) for t, a in latest.items()])
    return len(seed)


def backfill(through_season=None) -> dict:
    """
    Fetch every season from BACKFILL_FROM_SEASON to the current one, then store
    them in one transaction. Each season comes from nba_api; once nba_api fails,
    the remaining seasons come from balldontlie (which takes about 3 minutes a
    season at its free rate). Network calls happen before the write lock is
    taken, so requests are never blocked by a slow source. Raises SourceError
    if a season is unavailable from both.
    """
    through_season = through_season or config.season_of(store.today_et())
    with db.session() as conn:
        backup = make_backup(conn)
    fetched, used, primary_error = [], set(), None
    for season in range(config.BACKFILL_FROM_SEASON, through_season + 1):
        if primary_error is None:
            try:
                fetched.append((season, *primary.fetch_season(season)))
                used.add(primary.name)
                time.sleep(1)               # be gentle with stats.nba.com
                continue
            except SourceError as exc:
                primary_error = str(exc)
                log.warning('back-fill %s via %s failed, switching to %s: %s',
                            config.season_label(season), primary.name, backup.name, exc)
        try:
            log.info('back-fill %s via %s ...', config.season_label(season), backup.name)
            fetched.append((season, *backup.fetch_season(season)))
            used.add(backup.name)
        except SourceError as exc:
            raise SourceError(f'{primary_error} | {exc}') from exc
    source = '+'.join(sorted(used))
    added = {}
    with db.session(write=True) as conn:
        for season, games, teams in fetched:
            db.upsert_teams(conn, teams)
            added[season] = db.upsert_games(conn, games)
            log.info('back-fill %s: %d games', config.season_label(season), added[season])
        db.bump_data_version(conn)
        db.set_meta(conn, 'backfill_done', '1')
        db.set_meta(conn, 'last_refresh_ok', db.now_iso())
        db.set_meta(conn, 'last_refresh_source', source)
        db.set_meta(conn, 'last_refresh_error', '')
        conn.execute('INSERT INTO refresh_log (started_at, finished_at, source, status, '
                     'games_changed, message) VALUES (?,?,?,?,?,?)',
                     (db.now_iso(), db.now_iso(), source, 'ok' if primary_error is None else 'partial',
                      sum(added.values()), 'back-fill' + (f' ({primary_error})' if primary_error else '')))
    return added


def _age_seconds(stamp):
    if not stamp:
        return None
    then = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
    return (datetime.now(timezone.utc) - then).total_seconds()


def status() -> dict:
    with db.session() as conn:
        last_ok = db.get_meta(conn, 'last_refresh_ok')
        error = db.get_meta(conn, 'last_refresh_error', '')
        return {
            'data_as_of': last_ok,
            'age_seconds': _age_seconds(last_ok),
            'source': db.get_meta(conn, 'last_refresh_source'),
            'stale': bool(error),
            'last_error': error or None,
            'refreshing': _lock.locked(),
            'data_version': db.data_version(conn),
        }


def maybe_refresh(force=False) -> dict:
    """Refresh if the data is older than the window. Never raises."""
    if not force:
        st = status()
        if st['age_seconds'] is not None and st['age_seconds'] < config.REFRESH_WINDOW_S:
            return {'refreshed': False, 'reason': 'fresh'}
        with db.session() as conn:
            attempt = _age_seconds(db.get_meta(conn, 'last_refresh_attempt'))
        if st['stale'] and attempt is not None and attempt < RETRY_AFTER_FAILURE_S:
            return {'refreshed': False, 'reason': 'backoff'}
    if config.OFFLINE and isinstance(primary, NbaApiSource):
        return {'refreshed': False, 'reason': 'offline'}
    if not _lock.acquire(blocking=False):
        return {'refreshed': False, 'reason': 'in_progress'}
    started = db.now_iso()
    try:
        with db.session(write=True) as conn:
            db.set_meta(conn, 'last_refresh_attempt', started)
            needs_backfill = db.get_meta(conn, 'backfill_done') != '1'
        if needs_backfill:
            try:                         # first run, or an earlier back-fill failed
                added = backfill()
            except SourceError as exc:
                log.warning('back-fill failed: %s', exc)
            else:
                with db.session(write=True) as conn:
                    if db.get_meta(conn, 'provisional_model') == '1':
                        from . import training          # local import: training imports refresh
                        training.train_initial(conn)
                        db.set_meta(conn, 'provisional_model', '0')
                return {'refreshed': True, 'source': 'back-fill', 'backfill': added}
        season = config.season_of(store.today_et())
        errors = []
        games = teams = None
        used = None
        try:
            games, teams = primary.fetch_season(season)
            used = primary.name
        except SourceError as exc:
            errors.append(str(exc))
            try:
                today = store.today_et()
                with db.session() as conn:
                    backup = make_backup(conn)
                    oldest = conn.execute(
                        "SELECT MIN(game_date) FROM games WHERE season = ? AND status != 'final' "
                        'AND game_date < ?', (season, today.isoformat())).fetchone()[0]
                start, end = recent_window(today, date.fromisoformat(oldest) if oldest else None)
                games, teams = backup.fetch_window(start, end)
                used = backup.name
            except SourceError as exc2:
                errors.append(str(exc2))

        with db.session(write=True) as conn:
            if used is None:
                message = ' | '.join(errors)
                conn.execute('INSERT INTO refresh_log (started_at, finished_at, source, status, '
                             'games_changed, message) VALUES (?,?,?,?,?,?)',
                             (started, db.now_iso(), None, 'failed', 0, message))
                db.set_meta(conn, 'last_refresh_error', message)
                log.warning('refresh failed: %s', message)
                return {'refreshed': False, 'reason': 'failed', 'error': message}
            db.upsert_teams(conn, teams)
            changed = db.upsert_games(conn, games)
            if changed:
                db.bump_data_version(conn)
            conn.execute('INSERT INTO refresh_log (started_at, finished_at, source, status, '
                         'games_changed, message) VALUES (?,?,?,?,?,?)',
                         (started, db.now_iso(), used, 'ok' if not errors else 'partial', changed,
                          ' | '.join(errors) or None))
            db.set_meta(conn, 'last_refresh_ok', db.now_iso())
            db.set_meta(conn, 'last_refresh_source', used)
            db.set_meta(conn, 'last_refresh_error', '')
        log.info('refresh via %s: %d games changed', used, changed)
        return {'refreshed': True, 'source': used, 'games_changed': changed}
    finally:
        _lock.release()


def trigger(wait: float = 8.0) -> dict:
    """
    Start a refresh in the background if one is due and wait up to `wait`
    seconds for it, so a slow or failing source never blocks a request for long.
    """
    result = {}

    def run():
        result.update(maybe_refresh())

    worker = threading.Thread(target=run, daemon=True, name='refresh')
    worker.start()
    worker.join(wait)
    return result or {'refreshed': False, 'reason': 'in_progress'}
