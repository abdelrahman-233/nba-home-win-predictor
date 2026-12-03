"""
Training, online learning and the promotion check.

Training samples are all games from 2010-11 on that have a label. The label of
a game is the first user report of who won ("trust the first report") when
there is one, otherwise the official final score. A game reported by a user
becomes a training sample even before the data source has its result.

Retraining (yearly by default, or "retrain now"):
  1. refresh the data;
  2. holdout H = labelled games newer than the active model's training data
     (if fewer than MIN_NEW, the most recent FALLBACK_HOLDOUT games, which the
     active model has seen, so the check is then stricter on the challenger);
  3. challenger: C tuned by CV and fitted on the games before H;
  4. promote if challenger log loss on H <= active model's + tolerance; the
     promoted model is refitted on all labelled games including H;
  5. otherwise the candidate is recorded as rejected and the active model stays.
"""

import logging
import threading

import numpy as np
import pandas as pd

from . import config, db, model as mdl, refresh, store
from .features import FEATURES

log = logging.getLogger('nba.training')

MIN_NEW = 30
FALLBACK_HOLDOUT = 200

_lock = threading.Lock()


class RetrainBusy(RuntimeError):
    pass


def training_frame(conn) -> pd.DataFrame:
    _, frame, _ = store.get(conn)
    if frame.empty:
        return frame
    labels = db.feedback_labels(conn)
    df = frame[frame['season'] >= config.TRAIN_FROM_SEASON].copy()
    official = np.where(df['status'] == 'final',
                        (df['home_pts'] > df['away_pts']).astype(float), np.nan)
    reported = df['game_id'].map(labels)
    df[mdl.TARGET] = np.where(reported.notna(), reported, official)
    df['label_source'] = np.where(reported.notna(), 'feedback',
                                  np.where(df['status'] == 'final', 'official', None))
    df = df[df[mdl.TARGET].notna()].copy()
    df[mdl.TARGET] = df[mdl.TARGET].astype(int)
    df[FEATURES] = df[FEATURES].astype(float).fillna(0.0)
    df['game_date'] = pd.to_datetime(df['game_date'])
    return df.sort_values(['game_date', 'game_id']).reset_index(drop=True)


def season_check(df, C) -> dict | None:
    """Fit on seasons before the newest completed one, test on that season."""
    current = config.season_of(store.today_et())
    done = sorted(s for s in df['season'].unique() if s < current)
    if len(done) < 2:
        return None
    test_season = done[-1]
    train, test = df[df['season'] < test_season], df[df['season'] == test_season]
    m = mdl.fit(train, C)
    out = mdl.evaluate(test[mdl.TARGET], mdl.predict(m, test))
    out['season'] = config.season_label(int(test_season))
    out['elo_only_accuracy'] = float(((test['elo_home_win_prob'] >= 0.5) == test[mdl.TARGET]).mean())
    return out


def train_initial(conn) -> int:
    df = training_frame(conn)
    C, cv_mean, cv_std = mdl.tune_C(df)
    model = mdl.fit(df, C)
    metrics = {'cv_auc': cv_mean, 'cv_auc_std': cv_std, 'season_check': season_check(df, C),
               'train_seasons': [config.season_label(int(df['season'].min())),
                                 config.season_label(int(df['season'].max()))]}
    version = mdl.register(conn, model, trigger='initial', status='active', train_df=df, C=C,
                           metrics=metrics, n_feedback=int((df['label_source'] == 'feedback').sum()),
                           notes='Initial model fitted on all labelled games since 2010-11.')
    db.set_meta(conn, 'last_retrain_at', db.now_iso())
    log.info('initial model v%d: C=%s, CV AUC %.4f', version, C, cv_mean)
    return version


def retrain(trigger='manual', refresh_first=True) -> dict:
    if not _lock.acquire(blocking=False):
        raise RetrainBusy('a retraining run is already in progress')
    try:
        if refresh_first:
            refresh.maybe_refresh(force=True)
        with db.session() as conn:
            return _retrain(conn, trigger)
    finally:
        _lock.release()


def _retrain(conn, trigger) -> dict:
    df = training_frame(conn)
    champion_row = db.active_model_row(conn)
    champ_version, champion = mdl.load_active(conn)
    with db.session(write=True) as w:
        db.set_meta(w, 'last_retrain_at', db.now_iso())

    if champion is None:
        with db.session(write=True) as w:
            version = train_initial(w)
        return {'promoted': True, 'version': version, 'reason': 'no active model'}

    cutoff = pd.Timestamp(champion_row['trained_through'])
    new = df['game_date'] > cutoff
    overlap = False
    if new.sum() >= MIN_NEW:
        holdout_mask = new.to_numpy()
    else:
        overlap = True
        holdout_mask = np.zeros(len(df), dtype=bool)
        holdout_mask[-FALLBACK_HOLDOUT:] = True
    holdout, before = df[holdout_mask], df[~holdout_mask]

    C, cv_mean, cv_std = mdl.tune_C(before)
    challenger = mdl.fit(before, C)
    ll_challenger = mdl.evaluate(holdout[mdl.TARGET], mdl.predict(challenger, holdout))
    ll_champion = mdl.evaluate(holdout[mdl.TARGET], mdl.predict(champion, holdout))
    promoted = ll_challenger['log_loss'] <= ll_champion['log_loss'] + config.PROMOTION_TOLERANCE

    n_feedback = int((df['label_source'] == 'feedback').sum())
    promotion = {
        'holdout_games': int(len(holdout)),
        'holdout_from': str(holdout['game_date'].min().date()),
        'holdout_to': str(holdout['game_date'].max().date()),
        'holdout_feedback_labels': int((holdout['label_source'] == 'feedback').sum()),
        'holdout_overlaps_active_training': overlap,
        'challenger': ll_challenger, 'champion': ll_champion,
        'champion_version': champ_version, 'tolerance': config.PROMOTION_TOLERANCE,
        'promoted': bool(promoted),
    }
    metrics = {'cv_auc': cv_mean, 'cv_auc_std': cv_std, 'promotion': promotion,
               'train_seasons': [config.season_label(int(df['season'].min())),
                                 config.season_label(int(df['season'].max()))]}
    if promoted:
        final = mdl.fit(df, C)
        metrics['season_check'] = season_check(df, C)
        with db.session(write=True) as w:
            version = mdl.register(w, final, trigger=trigger, status='active', train_df=df, C=C,
                                   metrics=metrics, n_feedback=n_feedback,
                                   notes=f'Promoted over v{champ_version}.')
    else:
        with db.session(write=True) as w:
            version = mdl.register(w, challenger, trigger=trigger, status='rejected', train_df=before,
                                   C=C, metrics=metrics, n_feedback=n_feedback,
                                   notes=f'Rejected: log loss worse than active v{champ_version}.')
    log.info('retrain (%s): v%d %s, holdout %d games, log loss %.4f vs %.4f', trigger, version,
             'promoted' if promoted else 'rejected', len(holdout),
             ll_challenger['log_loss'], ll_champion['log_loss'])
    return {'promoted': bool(promoted), 'version': version, 'active_version':
            version if promoted else champ_version, 'promotion': promotion, 'C': C}


# ---- scheduler ------------------------------------------------------------------

class Scheduler(threading.Thread):
    """Checks every RETRAIN_CHECK seconds whether a retraining run is due."""

    def __init__(self):
        super().__init__(daemon=True, name='retrain-scheduler')
        self.stop_event = threading.Event()

    def due_in(self) -> float | None:
        with db.session() as conn:
            last = db.get_meta(conn, 'last_retrain_at')
        age = refresh._age_seconds(last)
        return None if age is None else config.RETRAIN_INTERVAL_S - age

    def run(self):
        while not self.stop_event.wait(config.RETRAIN_CHECK_S):
            try:
                due = self.due_in()
                if due is not None and due <= 0:
                    log.info('scheduled retraining is due')
                    retrain(trigger='scheduled')
            except RetrainBusy:
                pass
            except Exception:                       # keep the scheduler alive
                log.exception('scheduled retraining failed')

    def stop(self):
        self.stop_event.set()
