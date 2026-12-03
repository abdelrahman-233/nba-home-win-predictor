"""
NBA Basketball Game Outcome Prediction - Phase 4 Feature-Set Experiment
Compares two compact feature sets for the final logistic regression, each with
recency weighting of training games:

  scores-only  - computable from schedules and final scores alone
  box-score    - scores-only plus rolling offensive/defensive rating and four factors

The Phase III protocol is reused: tuning by 5-fold expanding-window CV on the
training seasons (ROC-AUC), validation on 2019-21, a single test on 2021-23
after refitting on train + validation. Recency weighting gives a game from
k seasons before the newest training season the weight decay**k; decay is
tuned jointly with the regularisation strength C.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Phase III' / 'src'))
from common import CONTINUOUS, CV_FOLDS, PRED_DIR, SEED, TARGET, evaluate, load_splits  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / 'results'
N_BOOT = 2000

SCORES_ONLY = [
    'elo_diff', 'elo_home', 'elo_away',
    'diff_ewm5_win', 'diff_last10_wins', 'diff_streak', 'diff_ewm5_margin',
    'diff_season_avg_margin', 'diff_venue_win_pct',
    'diff_rest_days', 'home_back_to_back', 'away_back_to_back', 'diff_games_last7',
    'is_playoffs',
]
BOX_SCORE = SCORES_ONLY[:-1] + [
    'diff_ewm5_off_rtg', 'diff_ewm20_off_rtg', 'diff_ewm5_def_rtg', 'diff_ewm20_def_rtg',
    'diff_ewm20_efg', 'diff_ewm20_tov_rate', 'diff_ewm20_orb_rate', 'diff_ewm20_ft_rate',
    'is_playoffs',
]
FULL = CONTINUOUS + ['is_playoffs']
FEATURE_SETS = {'scores-only': SCORES_ONLY, 'box-score': BOX_SCORE, 'full (Phase III)': FULL}

C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
DECAY_GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def make_model(C):
    return Pipeline([
        ('scale', StandardScaler()),
        ('model', LogisticRegression(penalty='l1', C=C, solver='liblinear',
                                     max_iter=5000, random_state=SEED)),
    ])


def recency_weights(seasons, decay):
    return decay ** (seasons.max() - seasons).to_numpy()


def fit(df, features, C, decay):
    model = make_model(C)
    model.fit(df[features], df[TARGET], model__sample_weight=recency_weights(df['season'], decay))
    return model


def cv_auc(train, features, C, decay):
    scores = []
    for tr, va in TimeSeriesSplit(n_splits=CV_FOLDS).split(train):
        model = fit(train.iloc[tr], features, C, decay)
        va_df = train.iloc[va]
        scores.append(roc_auc_score(va_df[TARGET], model.predict_proba(va_df[features])[:, 1]))
    return float(np.mean(scores)), float(np.std(scores))


def paired_auc_test(y, p_new, p_ref, rng):
    deltas = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        deltas.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_ref[idx]))
    deltas = np.array(deltas)
    return (float(deltas.mean()), [float(x) for x in np.percentile(deltas, [2.5, 97.5])],
            min(1.0, float(2 * min((deltas >= 0).mean(), (deltas <= 0).mean()))))


def main():
    train, val, test = load_splits()
    full = pd.concat([train, val], ignore_index=True)
    y_test = test[TARGET].to_numpy()
    p_phase3 = pd.read_csv(PRED_DIR / 'logistic_regression_test.csv')['prob_home_win'].to_numpy()
    rng = np.random.default_rng(SEED)

    print("=" * 80)
    print("PHASE 4 FEATURE-SET EXPERIMENT (logistic regression, L1, recency-weighted)")
    print("=" * 80)

    results = {}
    for name, features in FEATURE_SETS.items():
        grid = {(C, d): cv_auc(train, features, C, d) for C, d in itertools.product(C_GRID, DECAY_GRID)}
        (C, decay), (cv_mean, cv_std) = max(grid.items(), key=lambda kv: kv[1][0])
        unweighted_C, (unweighted_cv, _) = max(((c, grid[(c, 1.0)]) for c in C_GRID), key=lambda kv: kv[1][0])

        val_metrics = evaluate(val[TARGET], fit(train, features, C, decay).predict_proba(val[features])[:, 1])
        model = fit(full, features, C, decay)
        p_test = model.predict_proba(test[features])[:, 1]
        test_metrics = evaluate(y_test, p_test)
        p_unweighted = fit(full, features, unweighted_C, 1.0).predict_proba(test[features])[:, 1]
        delta = paired_auc_test(y_test, p_test, p_phase3, rng)
        coefs = pd.Series(model.named_steps['model'].coef_[0], index=features)

        results[name] = {
            'n_features': len(features), 'features': features,
            'best_C': C, 'best_decay': decay,
            'cv_auc': cv_mean, 'cv_auc_std': cv_std, 'cv_auc_unweighted': unweighted_cv,
            'val': val_metrics, 'test': test_metrics,
            'test_auc_unweighted': float(roc_auc_score(y_test, p_unweighted)),
            'delta_auc_vs_phase3': delta[0], 'delta_ci': delta[1], 'delta_p': delta[2],
            'nonzero_coefficients': int((coefs != 0).sum()),
            'coefficients': {k: float(v) for k, v in coefs.items()},
        }
        print(f"\n{name}: {len(features)} features | best C={C}, decay={decay}")
        print(f"  CV AUC {cv_mean:.4f} ± {cv_std:.4f} (unweighted best {unweighted_cv:.4f})")
        print(f"  val  acc {val_metrics['accuracy']:.4f} auc {val_metrics['roc_auc']:.4f}")
        print(f"  test acc {test_metrics['accuracy']:.4f} auc {test_metrics['roc_auc']:.4f} "
              f"log loss {test_metrics['log_loss']:.4f} brier {test_metrics['brier']:.4f} "
              f"(unweighted auc {results[name]['test_auc_unweighted']:.4f})")
        print(f"  vs Phase III LR: dAUC {delta[0]:+.4f} [{delta[1][0]:+.4f}, {delta[1][1]:+.4f}] p={delta[2]:.3f}")
        print(f"  non-zero coefficients: {results[name]['nonzero_coefficients']}; top: "
              + ', '.join(f"{k} {v:+.3f}" for k, v in coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(6).items()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / 'feature_set_experiment.json').write_text(json.dumps(results, indent=2))
    print(f"\n✓ Saved {RESULTS_DIR / 'feature_set_experiment.json'}")


if __name__ == '__main__':
    main()
