"""Application logic behind the API: start-up, game views, predictions, feedback."""

import json
import logging
import math
import threading
from datetime import date, datetime, timezone

import pandas as pd

from . import config, db, model as mdl, refresh, store, training
from .features import FEATURES

log = logging.getLogger('nba.service')


class NotFound(LookupError):
    pass


class BadRequest(ValueError):
    pass


# ---- start-up ---------------------------------------------------------------------

def bootstrap(background: bool | None = None):
    """
    Start-up: create the database, load the historical seed and make sure a
    model is active, so the API can answer at once. The live seasons (back-fill
    from 2023-24) are then fetched by a forced refresh, in a background thread
    unless running offline (tests). A model trained before the back-fill is
    marked provisional and retrained automatically once the back-fill succeeds.
    """
    db.init_db()
    with db.session(write=True) as conn:
        if db.count_games(conn) == 0:
            n = refresh.load_seed(conn)
            db.bump_data_version(conn)
            log.info('loaded %d historical games from the seed', n)
    with db.session(write=True) as conn:
        if db.active_model_row(conn) is None:
            training.train_initial(conn)
            if db.get_meta(conn, 'backfill_done') != '1':
                db.set_meta(conn, 'provisional_model', '1')
        backfill_needed = db.get_meta(conn, 'backfill_done') != '1'
    if not backfill_needed:
        return
    if background is None:
        background = not config.OFFLINE
    if background:
        threading.Thread(target=_complete_backfill, daemon=True, name='backfill').start()
    else:
        _complete_backfill()


def _complete_backfill():
    result = refresh.maybe_refresh(force=True)
    log.info('start-up back-fill: %s', result)


# ---- helpers -----------------------------------------------------------------------

def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if hasattr(v, 'item'):
        return v.item()
    return v


def team_info(teams, tid):
    t = teams.get(int(tid), {})
    return {'id': int(tid), 'abbr': t.get('abbr', str(tid)), 'city': t.get('city'), 'name': t.get('name')}


def tipoff_passed(row) -> bool:
    if row['status'] in ('live', 'final'):
        return True
    tip = row.get('tipoff_utc')
    if tip:
        return datetime.now(timezone.utc) >= datetime.fromisoformat(str(tip).replace('Z', '+00:00'))
    return date.fromisoformat(str(row['game_date'])[:10]) < store.today_et()


def _prediction(conn, row, version, model, dv, teams):
    """Prediction for one game, cached per (game, model version, data version)."""
    cached = conn.execute('SELECT * FROM predictions WHERE game_id = ? AND model_version = ? '
                          'AND data_version = ?', (row['game_id'], version, dv)).fetchone()
    if cached:
        out = json.loads(cached['explanation'])
        out['created_at'] = cached['created_at']
        return out
    home = team_info(teams, row['home_id'])['abbr']
    away = team_info(teams, row['away_id'])['abbr']
    out = mdl.explain(model, row, home, away)
    out['created_at'] = db.now_iso()
    features = {f: _clean(row[f]) for f in FEATURES}
    with db._write_lock:
        conn.execute('INSERT OR IGNORE INTO predictions (game_id, model_version, data_version, '
                     'home_win_prob, confidence, features, explanation, created_at) VALUES (?,?,?,?,?,?,?,?)',
                     (row['game_id'], version, dv, out['home_win_probability'], out['confidence'],
                      json.dumps(features), json.dumps(out), out['created_at']))
        conn.commit()
    return out


def _game_view(conn, row, teams, version, model, dv, full=False):
    row = {k: _clean(v) for k, v in row.items()}
    home, away = team_info(teams, row['home_id']), team_info(teams, row['away_id'])
    view = {
        'game_id': row['game_id'],
        'date': row['game_date'],
        'tipoff': row.get('tipoff_utc'),
        'season': config.season_label(int(row['season'])),
        'is_playoffs': bool(row['is_playoffs']),
        'status': row['status'],
        'home': home, 'away': away,
        'score': ({'home': row['home_pts'], 'away': row['away_pts']}
                  if row['status'] == 'final' else None),
        'can_report_result': (tipoff_passed(row)
                              and int(row['season']) >= config.season_of(store.today_et())),
    }
    if row['status'] == 'final':
        view['winner'] = home['abbr'] if row['home_pts'] > row['away_pts'] else away['abbr']
    report = db.feedback_label(conn, row['game_id'])
    view['reported_result'] = ({'winner': home['abbr'] if report['winner'] == 'home' else away['abbr'],
                                'reported_at': report['created_at']} if report else None)
    if model is None or row.get('elo_home') is None:
        view['prediction'] = None
        return view
    pred = _prediction(conn, row, version, model, dv, teams)
    view['prediction'] = pred if full else {
        k: pred[k] for k in ('home_win_probability', 'predicted_winner', 'confidence')}
    view['prediction']['model_version'] = version
    if view.get('winner'):
        view['prediction_correct'] = view['winner'] == pred['predicted_winner']
    if full:
        view['prediction']['top_reasons'] = pred['reasons'][:3]
        states = conn.execute('SELECT team_id, state FROM team_state WHERE team_id IN (?, ?)',
                              (home['id'], away['id'])).fetchall()
        view['team_state'] = {('home' if r['team_id'] == home['id'] else 'away'): json.loads(r['state'])
                              for r in states}
    return view


# ---- queries -------------------------------------------------------------------------

def games_on(day: date) -> dict:
    status = refresh.trigger()
    with db.session() as conn:
        dv, frame, _ = store.get(conn)
        version, model = mdl.load_active(conn)
        teams = db.teams_by_id(conn)
        rows = frame[frame['game_date'] == day.isoformat()]
        games = [_game_view(conn, r, teams, version, model, dv)
                 for r in rows.sort_values(['tipoff_utc', 'game_id'], na_position='last')
                 .to_dict('records')]
    return {'date': day.isoformat(), 'games': games, 'data': {**refresh.status(), 'refresh': status}}


def game_detail(game_id: str) -> dict:
    refresh.trigger()
    with db.session() as conn:
        dv, frame, _ = store.get(conn)
        rows = frame[frame['game_id'] == game_id]
        if rows.empty:
            raise NotFound(game_id)
        version, model = mdl.load_active(conn)
        view = _game_view(conn, rows.iloc[0].to_dict(), db.teams_by_id(conn), version, model, dv, full=True)
    view['data'] = refresh.status()
    return view


def report_result(game_id: str, winner: str) -> dict:
    """User feedback: who actually won. The first report becomes the training label."""
    if winner not in ('home', 'away'):
        raise BadRequest("winner must be 'home' or 'away'")
    with db.session(write=True) as conn:
        row = conn.execute('SELECT * FROM games WHERE game_id = ?', (game_id,)).fetchone()
        if row is None:
            raise NotFound(game_id)
        row = dict(row)
        if row['season'] < config.season_of(store.today_et()):
            raise BadRequest('results can only be reported for games of the current season')
        if not tipoff_passed(row):
            raise BadRequest('the game has not started yet; report the result after tip-off')
        first = db.add_feedback(conn, game_id, winner)
        label = db.feedback_label(conn, game_id)
        official = None
        if row['status'] == 'final':
            official = 'home' if row['home_pts'] > row['away_pts'] else 'away'
        counts = db.feedback_counts(conn, (db.active_model_row(conn) or {}).get('trained_at'))
    return {
        'game_id': game_id,
        'accepted': True,
        'used_as_label': first,
        'label': label['winner'],
        'message': ('Thanks! Your report is stored as the training label for this game.' if first else
                    'Thanks! This game already has a reported result; the first report is kept as its label.'),
        'official_result': official,
        'agrees_with_official': None if official is None else official == label['winner'],
        'feedback': counts,
    }


def model_card() -> dict:
    with db.session() as conn:
        active = db.active_model_row(conn)
        history = db.model_history(conn)
        last = db.get_meta(conn, 'last_retrain_at')
        counts = db.feedback_counts(conn, active['trained_at'] if active else None)
        dv, frame, _ = store.get(conn)
        season = config.season_of(store.today_et())
        version, model = mdl.load_active(conn)
    live = None
    if model is not None and active is not None:
        # only games the active model has not seen: finished after its training date
        played = frame[(frame['status'] == 'final')
                       & (frame['game_date'].astype(str).str[:10] > str(active['trained_through'])[:10])]
        if len(played):
            p = mdl.predict(model, played)
            y = (played['home_pts'] > played['away_pts']).astype(int)
            live = mdl.evaluate(y, p)
            live['elo_only_accuracy'] = float(((played['elo_home_win_prob'] >= 0.5) == y).mean())
            live['since'] = str(active['trained_through'])[:10]
            live['season'] = config.season_label(season)
            live['note'] = ('Games finished after the active model was trained: '
                            'a clean out-of-sample test.')
    age = refresh._age_seconds(last)
    return {
        'active': active,
        'features': FEATURES,
        'decay': config.DECAY,
        'confidence_bands': {'Toss-up': '50-55%', 'Lean': '55-65%', 'Strong favourite': '65% or more'},
        'current_season': live,
        'feedback': counts,
        'retraining': {
            'interval_seconds': config.RETRAIN_INTERVAL_S,
            'last_run_at': last,
            'next_due_in_seconds': None if age is None else max(0.0, config.RETRAIN_INTERVAL_S - age),
            'promotion_tolerance': config.PROMOTION_TOLERANCE,
        },
        'history': [{k: m[k] for k in ('version', 'trained_at', 'trigger', 'status', 'trained_through',
                                       'n_train', 'n_feedback', 'C', 'notes')}
                    | {'promotion': (m['metrics'] or {}).get('promotion'),
                       'cv_auc': (m['metrics'] or {}).get('cv_auc')}
                    for m in history],
    }


def health() -> dict:
    with db.session() as conn:
        n_games = db.count_games(conn)
        active = db.active_model_row(conn)
    return {'status': 'ok', 'games_stored': n_games,
            'model_version': active['version'] if active else None,
            'data': refresh.status(), 'today_et': store.today_et().isoformat()}
