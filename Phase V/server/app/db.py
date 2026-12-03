"""SQLite storage: schema and small query helpers."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    team_id     INTEGER PRIMARY KEY,
    abbr        TEXT NOT NULL,
    city        TEXT,
    name        TEXT
);
CREATE TABLE IF NOT EXISTS games (
    game_id     TEXT PRIMARY KEY,
    game_date   TEXT NOT NULL,          -- local (US Eastern) date, YYYY-MM-DD
    tipoff_utc  TEXT,                   -- ISO time, NULL for the historical seed
    season      INTEGER NOT NULL,       -- start year, 2026 = 2026-27
    is_playoffs INTEGER NOT NULL,
    home_id     INTEGER NOT NULL,
    away_id     INTEGER NOT NULL,
    home_pts    INTEGER,
    away_pts    INTEGER,
    status      TEXT NOT NULL,          -- scheduled | live | final
    source      TEXT NOT NULL,          -- seed | nba_api | balldontlie
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS games_date ON games (game_date);
CREATE TABLE IF NOT EXISTS team_state (
    team_id     INTEGER PRIMARY KEY,
    season      INTEGER NOT NULL,
    state       TEXT NOT NULL,          -- JSON snapshot after the team's latest game
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    game_id       TEXT NOT NULL,
    model_version INTEGER NOT NULL,
    data_version  INTEGER NOT NULL,
    home_win_prob REAL NOT NULL,
    confidence    TEXT NOT NULL,
    features      TEXT NOT NULL,        -- JSON feature vector
    explanation   TEXT NOT NULL,        -- JSON reasons
    created_at    TEXT NOT NULL,
    PRIMARY KEY (game_id, model_version, data_version)
);
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id     TEXT NOT NULL,
    winner      TEXT NOT NULL,          -- home | away
    is_label    INTEGER NOT NULL,       -- 1 = first report for the game (used for training)
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS feedback_game ON feedback (game_id);
CREATE TABLE IF NOT EXISTS models (
    version       INTEGER PRIMARY KEY,
    path          TEXT,                 -- NULL for rejected candidates
    trained_at    TEXT NOT NULL,
    trigger       TEXT NOT NULL,        -- initial | scheduled | manual
    status        TEXT NOT NULL,        -- active | retired | rejected
    trained_through TEXT,               -- date of the newest training game
    n_train       INTEGER,
    n_feedback    INTEGER,
    C             REAL,
    decay         REAL,
    metrics       TEXT,                 -- JSON
    coefficients  TEXT,                 -- JSON
    notes         TEXT
);
CREATE TABLE IF NOT EXISTS refresh_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    source      TEXT,
    status      TEXT,                   -- ok | failed | partial
    games_changed INTEGER,
    message     TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

_write_lock = threading.RLock()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def connect() -> sqlite3.Connection:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA foreign_keys=ON')
    return conn


@contextmanager
def session(write: bool = False):
    """A connection that commits on success; writes are serialised."""
    conn = connect()
    try:
        if write:
            with _write_lock:
                yield conn
                conn.commit()
        else:
            yield conn
    finally:
        conn.close()


def init_db():
    with session(write=True) as conn:
        conn.executescript(SCHEMA)


# ---- meta ---------------------------------------------------------------------

def get_meta(conn, key, default=None):
    row = conn.execute('SELECT value FROM meta WHERE key = ?', (key,)).fetchone()
    return row['value'] if row else default


def set_meta(conn, key, value):
    conn.execute('INSERT INTO meta (key, value) VALUES (?, ?) '
                 'ON CONFLICT(key) DO UPDATE SET value = excluded.value', (key, str(value)))


def data_version(conn) -> int:
    return int(get_meta(conn, 'data_version', 0))


def bump_data_version(conn) -> int:
    v = data_version(conn) + 1
    set_meta(conn, 'data_version', v)
    return v


# ---- games --------------------------------------------------------------------

GAME_COLS = ['game_id', 'game_date', 'tipoff_utc', 'season', 'is_playoffs', 'home_id',
             'away_id', 'home_pts', 'away_pts', 'status', 'source']


def upsert_games(conn, games: list[dict]) -> int:
    """Insert or update games; returns how many rows changed (new or different)."""
    changed = 0
    stamp = now_iso()
    for g in games:
        old = conn.execute('SELECT * FROM games WHERE game_id = ?', (g['game_id'],)).fetchone()
        if old is not None and all(old[c] == g.get(c) for c in GAME_COLS if c != 'source'):
            continue
        if old is not None and old['status'] == 'final' and g.get('status') != 'final':
            continue        # never downgrade a final result
        conn.execute(
            f"INSERT INTO games ({', '.join(GAME_COLS)}, updated_at) "
            f"VALUES ({', '.join('?' * len(GAME_COLS))}, ?) "
            "ON CONFLICT(game_id) DO UPDATE SET "
            + ', '.join(f'{c} = excluded.{c}' for c in GAME_COLS[1:]) + ', updated_at = excluded.updated_at',
            [g.get(c) for c in GAME_COLS] + [stamp])
        changed += 1
    return changed + _merge_backup_duplicates(conn)


def _merge_backup_duplicates(conn) -> int:
    """
    A game first stored from balldontlie ('BDL<id>') and later returned by
    NBA.com under its NBA id is the same game: move its feedback to the NBA id
    and drop the BDL row and its cached predictions.
    """
    pairs = conn.execute(
        "SELECT b.game_id AS bdl, n.game_id AS nba FROM games b JOIN games n "
        "ON n.game_date = b.game_date AND n.home_id = b.home_id AND n.away_id = b.away_id "
        "AND n.game_id NOT LIKE 'BDL%' WHERE b.game_id LIKE 'BDL%'").fetchall()
    for bdl, nba in pairs:
        conn.execute('UPDATE feedback SET game_id = ? WHERE game_id = ?', (nba, bdl))
        conn.execute('UPDATE feedback SET is_label = 0 WHERE game_id = ? AND is_label = 1 AND id > '
                     '(SELECT MIN(id) FROM feedback WHERE game_id = ? AND is_label = 1)', (nba, nba))
        conn.execute('DELETE FROM predictions WHERE game_id = ?', (bdl,))
        conn.execute('DELETE FROM games WHERE game_id = ?', (bdl,))
    return len(pairs)


def upsert_teams(conn, teams: list[dict]):
    conn.executemany(
        'INSERT INTO teams (team_id, abbr, city, name) VALUES (:team_id, :abbr, :city, :name) '
        'ON CONFLICT(team_id) DO UPDATE SET abbr = excluded.abbr, city = excluded.city, name = excluded.name',
        teams)


def games_frame(conn) -> pd.DataFrame:
    return pd.read_sql_query('SELECT * FROM games', conn, dtype={'game_id': str})


def teams_by_id(conn) -> dict:
    return {r['team_id']: dict(r) for r in conn.execute('SELECT * FROM teams')}


def count_games(conn) -> int:
    return conn.execute('SELECT COUNT(*) FROM games').fetchone()[0]


# ---- feedback -----------------------------------------------------------------

def add_feedback(conn, game_id, winner) -> bool:
    """Store a report; returns True when it is the first for the game (the label)."""
    first = conn.execute('SELECT 1 FROM feedback WHERE game_id = ? AND is_label = 1',
                         (game_id,)).fetchone() is None
    conn.execute('INSERT INTO feedback (game_id, winner, is_label, created_at) VALUES (?, ?, ?, ?)',
                 (game_id, winner, int(first), now_iso()))
    return first


def feedback_labels(conn) -> dict:
    """game_id -> 1 if the first report says the home team won, else 0."""
    return {r['game_id']: int(r['winner'] == 'home')
            for r in conn.execute('SELECT game_id, winner FROM feedback WHERE is_label = 1')}


def feedback_label(conn, game_id):
    row = conn.execute('SELECT winner, created_at FROM feedback WHERE game_id = ? AND is_label = 1',
                       (game_id,)).fetchone()
    return dict(row) if row else None


def feedback_counts(conn, since: str | None = None) -> dict:
    total = conn.execute('SELECT COUNT(*) FROM feedback').fetchone()[0]
    labels = conn.execute('SELECT COUNT(*) FROM feedback WHERE is_label = 1').fetchone()[0]
    new = labels
    if since:
        new = conn.execute('SELECT COUNT(*) FROM feedback WHERE is_label = 1 AND created_at > ?',
                           (since,)).fetchone()[0]
    return {'reports': total, 'labels': labels, 'labels_since_last_training': new}


# ---- models -------------------------------------------------------------------

def active_model_row(conn):
    row = conn.execute("SELECT * FROM models WHERE status = 'active' "
                       'ORDER BY version DESC LIMIT 1').fetchone()
    return model_dict(row) if row else None


def model_dict(row):
    d = dict(row)
    for k in ('metrics', 'coefficients'):
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d


def model_history(conn):
    return [model_dict(r) for r in conn.execute('SELECT * FROM models ORDER BY version DESC')]


def next_model_version(conn) -> int:
    return (conn.execute('SELECT MAX(version) FROM models').fetchone()[0] or 0) + 1
