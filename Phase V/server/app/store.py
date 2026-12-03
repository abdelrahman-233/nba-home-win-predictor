"""
In-memory feature table, rebuilt when the data version changes.

The engine runs over every stored game (about 70,000, ~1 s), so all features
of all games, past and upcoming, come from the same code path. After a rebuild
the current team states are written to the team_state table.
"""

import json
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, db
from .features import compute_features, team_snapshot

ET = ZoneInfo('America/New_York')

_lock = threading.Lock()
_cache = {'version': None, 'frame': None, 'states': None}


def today_et():
    return datetime.now(ET).date()


def get(conn):
    """(data_version, frame, states). frame: one row per game, games + features."""
    version = db.data_version(conn)
    with _lock:
        if _cache['version'] == version and _cache['frame'] is not None:
            return version, _cache['frame'], _cache['states']
        games = db.games_frame(conn)
        if games.empty:
            return version, games, {}
        feats, states = compute_features(games, return_states=True)
        frame = (games.sort_values(['game_date', 'game_id'], kind='mergesort').reset_index(drop=True)
                 .merge(feats.drop(columns=['is_playoffs']), on='game_id', how='left'))
        _cache.update(version=version, frame=frame, states=states)
    _write_team_state(conn, states)
    return version, frame, states


def invalidate():
    with _lock:
        _cache.update(version=None, frame=None, states=None)


def _write_team_state(conn, states):
    season = config.season_of(today_et())
    stamp = db.now_iso()
    with db._write_lock:
        known = {r[0] for r in conn.execute('SELECT team_id FROM teams')}
        rows = [(tid, season, json.dumps(team_snapshot(st, season)), stamp)
                for tid, st in states.items() if tid in known and st.last_season == season]
        conn.executemany(
            'INSERT INTO team_state (team_id, season, state, updated_at) VALUES (?,?,?,?) '
            'ON CONFLICT(team_id) DO UPDATE SET season = excluded.season, state = excluded.state, '
            'updated_at = excluded.updated_at', rows)
        conn.commit()


def frame_for_games(frame: pd.DataFrame, game_ids) -> pd.DataFrame:
    return frame[frame['game_id'].isin(set(game_ids))]
