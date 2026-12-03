"""
Final model: L1 logistic regression on the 14 score-only features with recency
weights decay**(newest season - season) and C tuned by expanding-window CV
(the Phase 4 design). Also the model registry, predictions and explanations.
"""

import json
import math
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config, db
from .features import FEATURES

TARGET = 'home_team_win'


# ---- training -----------------------------------------------------------------

def make_model(C):
    return Pipeline([
        ('scale', StandardScaler()),
        ('model', LogisticRegression(penalty='l1', C=C, solver='liblinear',
                                     max_iter=5000, random_state=config.SEED)),
    ])


def recency_weights(seasons, decay=config.DECAY):
    seasons = np.asarray(seasons)
    return decay ** (seasons.max() - seasons)


def fit(df, C, decay=config.DECAY):
    model = make_model(C)
    model.fit(df[FEATURES], df[TARGET], model__sample_weight=recency_weights(df['season'], decay))
    return model


def tune_C(df, decay=config.DECAY):
    """Pick C by 5-fold expanding-window CV (ROC-AUC); returns (C, cv_mean, cv_std)."""
    df = df.sort_values(['game_date', 'game_id']).reset_index(drop=True)
    best = None
    for C in config.C_GRID:
        scores = []
        for tr, va in TimeSeriesSplit(n_splits=config.CV_FOLDS).split(df):
            model = fit(df.iloc[tr], C, decay)
            part = df.iloc[va]
            scores.append(roc_auc_score(part[TARGET], model.predict_proba(part[FEATURES])[:, 1]))
        result = (C, float(np.mean(scores)), float(np.std(scores)))
        if best is None or result[1] > best[1]:
            best = result
    return best


def evaluate(y, prob) -> dict:
    y = np.asarray(y)
    prob = np.clip(np.asarray(prob, dtype=float), 1e-15, 1 - 1e-15)
    out = {'n': int(len(y)),
           'accuracy': float(accuracy_score(y, prob >= 0.5)),
           'log_loss': float(log_loss(y, prob, labels=[0, 1])),
           'brier': float(brier_score_loss(y, prob))}
    out['roc_auc'] = float(roc_auc_score(y, prob)) if len(set(y)) > 1 else None
    return out


def coefficients(model) -> dict:
    lr = model.named_steps['model']
    coefs = {f: float(w) for f, w in zip(FEATURES, lr.coef_[0])}
    coefs['intercept'] = float(lr.intercept_[0])
    return coefs


# ---- registry -----------------------------------------------------------------

_cache = {'version': None, 'model': None}
_cache_lock = threading.Lock()


def save_model(model, version: int) -> Path:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.MODELS_DIR / f'model_v{version}.joblib'
    joblib.dump({'pipeline': model, 'features': FEATURES, 'version': version}, path)
    return path


def register(conn, model, *, trigger, status, train_df, C, metrics, notes='', n_feedback=0) -> int:
    """Store a trained model (or a rejected candidate) in the registry."""
    version = db.next_model_version(conn)
    path = str(save_model(model, version)) if status == 'active' else None
    if status == 'active':
        conn.execute("UPDATE models SET status = 'retired' WHERE status = 'active'")
    conn.execute(
        'INSERT INTO models (version, path, trained_at, trigger, status, trained_through, n_train, '
        'n_feedback, C, decay, metrics, coefficients, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
        (version, path, db.now_iso(), trigger, status,
         str(pd.to_datetime(train_df['game_date']).max().date()), int(len(train_df)), int(n_feedback),
         float(C), config.DECAY, json.dumps(metrics), json.dumps(coefficients(model)), notes))
    return version


def load_active(conn):
    """(version, pipeline) of the active model, cached in memory."""
    row = db.active_model_row(conn)
    if row is None:
        return None, None
    with _cache_lock:
        if _cache['version'] != row['version']:
            path = Path(row['path'])
            if not path.is_absolute() or not path.exists():
                path = config.MODELS_DIR / Path(row['path']).name
            _cache['model'] = joblib.load(path)['pipeline']
            _cache['version'] = row['version']
        return _cache['version'], _cache['model']


# ---- prediction and explanation -------------------------------------------------

def confidence_label(p_home: float) -> str:
    p = max(p_home, 1 - p_home)
    if p < 0.55:
        return 'Toss-up'
    if p < 0.65:
        return 'Lean'
    return 'Strong favourite'


def _streak(s):
    s = int(s)
    return 'no games yet' if s == 0 else (f'W{s}' if s > 0 else f'L{-s}')


def _pct(x):
    return '–' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.0%}'


def _num(x, fmt):
    return '–' if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def reason_text(f, r, home, away):
    """Plain-language description of one feature's value for this matchup."""
    if f == 'elo_diff':
        v = r['elo_diff']
        if abs(v) < 5:
            return 'The two teams have almost the same Elo rating'
        return f'{home if v > 0 else away} rated {abs(v):.0f} Elo points higher'
    if f == 'elo_home':
        return f"{home}'s Elo rating is {r['elo_home']:.0f} (league average 1505)"
    if f == 'elo_away':
        return f"{away}'s Elo rating is {r['elo_away']:.0f} (league average 1505)"
    if f == 'diff_ewm5_win':
        return (f'Recent win rate (last ~5 games, weighted): {home} {_pct(r["home_ewm5_win"])}, '
                f'{away} {_pct(r["away_ewm5_win"])}')
    if f == 'diff_last10_wins':
        return (f'Wins in last 10 games: {home} {_num(r["home_last10_wins"], ".0f")}, '
                f'{away} {_num(r["away_last10_wins"], ".0f")}')
    if f == 'diff_streak':
        return f'Current streak: {home} {_streak(r["home_streak"])}, {away} {_streak(r["away_streak"])}'
    if f == 'diff_ewm5_margin':
        return (f'Recent point margin per game: {home} {_num(r["home_ewm5_margin"], "+.1f")}, '
                f'{away} {_num(r["away_ewm5_margin"], "+.1f")}')
    if f == 'diff_season_avg_margin':
        return (f'Season point margin per game: {home} {r["home_season_avg_margin"]:+.1f}, '
                f'{away} {r["away_season_avg_margin"]:+.1f}')
    if f == 'diff_venue_win_pct':
        return (f'{home} at home {_pct(r["home_venue_win_pct"])}, {away} on the road '
                f'{_pct(r["away_venue_win_pct"])} this season (shrunk toward 50%)')
    if f == 'diff_rest_days':
        days = lambda d: f'{int(d)}+ days' if d >= 7 else f'{int(d)} day' + ('s' if d != 1 else '')
        return f'Rest before the game: {home} {days(r["home_rest_days"])}, {away} {days(r["away_rest_days"])}'
    if f == 'home_back_to_back':
        return f'{home} ' + ('play the second night of a back-to-back' if r[f] else 'are not on a back-to-back')
    if f == 'away_back_to_back':
        return f'{away} ' + ('play the second night of a back-to-back' if r[f] else 'are not on a back-to-back')
    if f == 'diff_games_last7':
        return f'Games in the last 7 days: {home} {int(r["home_games_last7"])}, {away} {int(r["away_games_last7"])}'
    if f == 'is_playoffs':
        return 'Playoff game' if r[f] else 'Regular-season game'
    return f


def predict(model, rows: pd.DataFrame) -> np.ndarray:
    X = rows[FEATURES].astype(float).fillna(0.0)
    return model.predict_proba(X)[:, 1]


def explain(model, row: dict, home: str, away: str) -> dict:
    """
    Probability, label and per-feature reasons for one game.

    Contribution c_j = w_j * z_j, with z_j the standardised value; it is the
    feature's push on the log-odds relative to an average matchup (z = 0).
    effect_pp is the change in home win probability (percentage points) from
    removing that one push.
    """
    scaler, lr = model.named_steps['scale'], model.named_steps['model']
    x = np.array([[0.0 if row[f] is None or (isinstance(row[f], float) and math.isnan(row[f]))
                   else float(row[f]) for f in FEATURES]])
    z = scaler.transform(pd.DataFrame(x, columns=FEATURES))[0]
    w = lr.coef_[0]
    contrib = w * z
    logit = float(lr.intercept_[0] + contrib.sum())
    p = 1 / (1 + math.exp(-logit))
    reasons = []
    for f, c in zip(FEATURES, contrib):
        if w[FEATURES.index(f)] == 0:
            continue                      # dropped by the L1 penalty
        p_without = 1 / (1 + math.exp(-(logit - c)))
        reasons.append({
            'feature': f,
            'value': None if math.isnan(x[0][FEATURES.index(f)]) else round(float(x[0][FEATURES.index(f)]), 3),
            'effect': round(float(c), 4),
            'effect_pp': round(100 * (p - p_without), 1),
            'favours': home if c > 0 else away,
            'text': reason_text(f, row, home, away),
        })
    reasons.sort(key=lambda r: abs(r['effect']), reverse=True)
    return {
        'home_win_probability': round(p, 4),
        'predicted_winner': home if p >= 0.5 else away,
        'confidence': confidence_label(p),
        'baseline': round(1 / (1 + math.exp(-float(lr.intercept_[0]))), 4),
        'reasons': reasons,
    }
