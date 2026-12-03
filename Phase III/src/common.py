"""
NBA Basketball Game Outcome Prediction - Shared Experiment Harness
Phase 3: Same data, tuning protocol and metrics for every supervised model

Protocol (identical for every model):
1. Tune hyperparameters on the training seasons (2010-11..2018-19) with a
   5-fold expanding-window TimeSeriesSplit, scored by ROC-AUC. Whether to use
   the 60 one-hot team columns is tuned as a hyperparameter too.
2. Evaluate the tuned model on the validation seasons (2019-20..2020-21).
3. Refit the same configuration on train + validation and evaluate once on
   the test seasons (2021-22..2022-23).
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PHASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PHASE_DIR / 'data'
RESULTS_DIR = PHASE_DIR / 'results'
PRED_DIR = RESULTS_DIR / 'predictions'
MODEL_DIR = RESULTS_DIR / 'models'

CV_FOLDS = 5
SEED = 42
TARGET = 'home_team_win'

CONFIG = json.loads((DATA_DIR / 'nba_pregame_feature_config.json').read_text())
CONTINUOUS = CONFIG['continuous_features']
TEAMS = CONFIG['team_features']
FEATURES = CONTINUOUS + ['is_playoffs'] + TEAMS


def load_splits():
    """Train, validation and test frames in chronological order."""
    splits = {}
    for name in ('train', 'val', 'test'):
        df = pd.read_csv(DATA_DIR / f'nba_pregame_{name}.csv', parse_dates=['game_date'])
        splits[name] = df.sort_values(['game_date', 'game_id']).reset_index(drop=True)
    return splits['train'], splits['val'], splits['test']


def build_pipeline(estimator, scale=True):
    """
    Preprocessing + model. Continuous features are standardized (fit on the
    training fold only); team one-hots pass through or are dropped, set by the
    'prep__teams' hyperparameter.
    """
    prep = ColumnTransformer([
        ('continuous', StandardScaler() if scale else 'passthrough', CONTINUOUS),
        ('playoffs', 'passthrough', ['is_playoffs']),
        ('teams', 'passthrough', TEAMS),
    ])
    return Pipeline([('prep', prep), ('model', estimator)])


def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]


def evaluate(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        'accuracy': accuracy_score(y, pred),
        'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred),
        'f1': f1_score(y, pred),
        'roc_auc': roc_auc_score(y, prob),
        'log_loss': log_loss(y, np.clip(prob, 1e-15, 1 - 1e-15)),
        'brier': brier_score_loss(y, prob),
    }


def save_predictions(slug, split, df, prob):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        'game_id': df['game_id'],
        'game_date': df['game_date'],
        'season': df['season'],
        'y_true': df[TARGET],
        'prob_home_win': prob,
        'y_pred': (prob >= 0.5).astype(int),
    }).to_csv(PRED_DIR / f'{slug}_{split}.csv', index=False)


def run_experiment(name, slug, estimator, param_grid, scale=True, calibrate=False,
                   n_iter=None, notes=''):
    """
    Tune, validate and test one model; write results/<slug>.json and the
    validation/test predictions.

    calibrate: wrap the final fits in sigmoid (Platt) calibration, for models
        such as SVMs that output margins instead of probabilities.
    n_iter: use a randomized search with this many candidates instead of a
        full grid.
    """
    print("=" * 80)
    print(f"{name.upper()}")
    print("=" * 80)

    train, val, test = load_splits()
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]
    full = pd.concat([train, val], ignore_index=True)

    pipe = build_pipeline(estimator, scale=scale)
    grid = {f'model__{k}': v for k, v in param_grid.items()}
    grid['prep__teams'] = ['passthrough', 'drop']
    cv = TimeSeriesSplit(n_splits=CV_FOLDS)
    search_args = dict(cv=cv, scoring='roc_auc', n_jobs=-1, return_train_score=True)
    if n_iter:
        search = RandomizedSearchCV(pipe, grid, n_iter=n_iter, random_state=SEED, **search_args)
    else:
        search = GridSearchCV(pipe, grid, **search_args)

    print(f"\n[STEP 1] Tuning on {len(train):,} training games "
          f"({CV_FOLDS}-fold time-series CV, ROC-AUC)...")
    start = time.time()
    search.fit(X_train, y_train)
    tune_seconds = time.time() - start
    best = search.best_index_
    fold_scores = [search.cv_results_[f'split{i}_test_score'][best] for i in range(CV_FOLDS)]
    n_candidates = len(search.cv_results_['params'])
    print(f"✓ {n_candidates} configurations in {tune_seconds:.1f}s")
    print(f"  best: {search.best_params_}")
    print(f"  CV ROC-AUC: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f} "
          f"(folds: {', '.join(f'{s:.3f}' for s in fold_scores)})")

    def fit_final(X, y):
        model = clone(search.best_estimator_)
        if calibrate:
            model = CalibratedClassifierCV(model, method='sigmoid', cv=TimeSeriesSplit(n_splits=3))
        start = time.time()
        model.fit(X, y)
        return model, time.time() - start

    print("\n[STEP 2] Validation seasons (model fit on train)...")
    model, fit_seconds = fit_final(X_train, y_train)
    train_metrics = evaluate(y_train, predict_proba(model, X_train))
    val_prob = predict_proba(model, X_val)
    val_metrics = evaluate(y_val, val_prob)
    save_predictions(slug, 'val', val, val_prob)
    print(f"  accuracy {val_metrics['accuracy']:.4f} | ROC-AUC {val_metrics['roc_auc']:.4f} | "
          f"log loss {val_metrics['log_loss']:.4f}  (train accuracy {train_metrics['accuracy']:.4f})")

    print("\n[STEP 3] Test seasons (model refit on train + validation)...")
    model, _ = fit_final(full[FEATURES], full[TARGET])
    start = time.time()
    test_prob = predict_proba(model, test[FEATURES])
    predict_seconds = time.time() - start
    test_metrics = evaluate(test[TARGET], test_prob)
    save_predictions(slug, 'test', test, test_prob)
    print(f"  accuracy {test_metrics['accuracy']:.4f} | ROC-AUC {test_metrics['roc_auc']:.4f} | "
          f"log loss {test_metrics['log_loss']:.4f}")

    result = {
        'model': name,
        'slug': slug,
        'notes': notes,
        'search': 'randomized' if n_iter else 'grid',
        'n_candidates': n_candidates,
        'param_grid': {k: [str(v) for v in vals] for k, vals in grid.items()},
        'best_params': {k: str(v) for k, v in search.best_params_.items()},
        'uses_team_onehot': search.best_params_['prep__teams'] == 'passthrough',
        'cv_roc_auc_mean': float(np.mean(fold_scores)),
        'cv_roc_auc_std': float(np.std(fold_scores)),
        'cv_roc_auc_folds': [float(s) for s in fold_scores],
        'cv_train_roc_auc_mean': float(search.cv_results_['mean_train_score'][best]),
        'train': train_metrics,
        'val': val_metrics,
        'test': test_metrics,
        'tune_seconds': tune_seconds,
        'fit_seconds': fit_seconds,
        'predict_seconds': predict_seconds,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f'{slug}.json').write_text(json.dumps(result, indent=2))
    # Unfitted tuned configuration, so later analyses can refit it exactly
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({'pipeline': clone(search.best_estimator_), 'calibrate': calibrate},
                MODEL_DIR / f'{slug}.joblib')
    print(f"\n✓ Results saved to {RESULTS_DIR / f'{slug}.json'}")
    return result
