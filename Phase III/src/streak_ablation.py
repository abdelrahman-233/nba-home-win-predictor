"""
NBA Basketball Game Outcome Prediction - Streak / Form Ablation
Phase 3: Does a win/loss streak carry information beyond team strength (Elo)?

The tuned logistic regression and XGBoost configurations are refit on feature
subsets that remove or isolate the streak and rolling-form columns. Each
subset is scored with the same 5-fold time-series CV on the training seasons
and once on the test seasons (refit on train + validation), and the test AUC
change against the full feature set is tested with a paired bootstrap.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (CONTINUOUS, CV_FOLDS, MODEL_DIR, RESULTS_DIR, SEED, TARGET, TEAMS,
                    evaluate, load_splits)

N_BOOT = 2000

STREAK = [c for c in CONTINUOUS if c.endswith('_streak')]
WL_FORM = STREAK + [c for c in CONTINUOUS if c.endswith('_win') or 'last10_wins' in c]
ROLLING = [c for c in CONTINUOUS if 'ewm' in c or 'last10' in c or c.endswith('_streak')]
ELO = [c for c in CONTINUOUS if c.startswith('elo_')]

SUBSETS = {
    'full': CONTINUOUS,
    'no streak': [c for c in CONTINUOUS if c not in STREAK],
    'no W/L form (streak, ewm win, last10)': [c for c in CONTINUOUS if c not in WL_FORM],
    'no rolling form at all': [c for c in CONTINUOUS if c not in ROLLING],
    'no Elo': [c for c in CONTINUOUS if c not in ELO],
    'Elo only': ELO,
    'Elo + streak': ELO + STREAK,
    'Elo + W/L form': ELO + WL_FORM,
    'streak only': STREAK,
}


def subset_pipeline(slug, continuous):
    """Tuned model from run_experiment, with its preprocessing narrowed to `continuous`."""
    tuned = joblib.load(MODEL_DIR / f'{slug}.joblib')['pipeline']
    prep_params = tuned.named_steps['prep'].get_params()
    scale = prep_params['continuous'] != 'passthrough'
    prep = ColumnTransformer([
        ('continuous', StandardScaler() if scale else 'passthrough', continuous),
        ('playoffs', 'passthrough', ['is_playoffs']),
        ('teams', prep_params['teams'], TEAMS),
    ])
    return Pipeline([('prep', prep), ('model', clone(tuned.named_steps['model']))])


def paired_bootstrap(y, p_full, p_sub, rng):
    n = len(y)
    deltas = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        deltas.append(roc_auc_score(y[idx], p_sub[idx]) - roc_auc_score(y[idx], p_full[idx]))
    deltas = np.array(deltas)
    return deltas.mean(), np.percentile(deltas, [2.5, 97.5]), 2 * min((deltas >= 0).mean(), (deltas <= 0).mean())


def streak_profile(train):
    """Home win rate by streak difference, raw and after Elo (train seasons only)."""
    elo_prob = 1 / (1 + 10 ** (-(train['elo_diff'] + 100) / 400))
    bins = [-np.inf, -6, -3, -1, 0, 2, 5, np.inf]
    labels = ['<= -6', '-5..-3', '-2..-1', '0', '1..2', '3..5', '>= 6']
    df = pd.DataFrame({'bucket': pd.cut(train['diff_streak'], bins=bins, labels=labels),
                       'win': train[TARGET], 'elo_prob': elo_prob})
    out = df.groupby('bucket', observed=True).agg(games=('win', 'size'), home_win_rate=('win', 'mean'),
                                                  elo_expected=('elo_prob', 'mean'))
    out['win_minus_elo'] = out['home_win_rate'] - out['elo_expected']
    return out


def main():
    train, val, test = load_splits()
    full = pd.concat([train, val], ignore_index=True)
    y_test = test[TARGET].to_numpy()
    cv = TimeSeriesSplit(n_splits=CV_FOLDS)
    rng = np.random.default_rng(SEED)

    print("=" * 80)
    print("STREAK / FORM ABLATION")
    print("=" * 80)
    print(f"streak columns: {STREAK}")
    print(f"W/L form columns: {WL_FORM}")

    rows, coefs = [], None
    for slug in ('logistic_regression', 'xgboost'):
        test_probs = {}
        for name, cols in SUBSETS.items():
            features = cols + ['is_playoffs'] + TEAMS
            pipe = subset_pipeline(slug, cols)
            cv_auc = cross_val_score(pipe, train[features], train[TARGET], cv=cv,
                                     scoring='roc_auc', n_jobs=-1)
            model = clone(pipe).fit(full[features], full[TARGET])
            prob = model.predict_proba(test[features])[:, 1]
            test_probs[name] = prob
            m = evaluate(y_test, prob)
            row = {'model': slug, 'subset': name, 'n_continuous': len(cols),
                   'cv_auc': cv_auc.mean(), 'cv_auc_std': cv_auc.std(),
                   'test_accuracy': m['accuracy'], 'test_auc': m['roc_auc'],
                   'test_log_loss': m['log_loss']}
            if name != 'full':
                d, ci, p = paired_bootstrap(y_test, test_probs['full'], prob, rng)
                row.update(delta_test_auc=d, delta_ci_low=ci[0], delta_ci_high=ci[1], delta_p=p)
            rows.append(row)
            print(f"  {slug:20s} {name:40s} CV {cv_auc.mean():.4f}  "
                  f"test acc {m['accuracy']:.4f} auc {m['roc_auc']:.4f}"
                  + (f"  dAUC {row['delta_test_auc']:+.4f} (p={row['delta_p']:.3f})" if name != 'full' else ''))
            if slug == 'logistic_regression' and name == 'full':
                lr = model.named_steps['model']
                names = model.named_steps['prep'].get_feature_names_out()
                coefs = pd.Series(lr.coef_[0], index=[n.split('__', 1)[1] for n in names])

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / 'streak_ablation.csv', index=False)

    coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
    coefs.rename('coef_per_sd').to_csv(RESULTS_DIR / 'lr_coefficients.csv')
    print("\nLogistic regression coefficients (per standard deviation, L1, refit on train+val):")
    print(f"  non-zero: {(coefs != 0).sum()} of {len(coefs)}")
    print(coefs[coefs != 0].head(15).to_string(float_format=lambda x: f'{x:+.4f}'))
    print("  streak columns:", {c: round(float(coefs.get(c, 0)), 4) for c in STREAK})

    profile = streak_profile(train)
    profile.to_csv(RESULTS_DIR / 'streak_profile.csv')
    print("\nHome win rate by streak difference vs Elo expectation (train seasons):")
    print(profile.to_string(float_format=lambda x: f'{x:.3f}'))
    print(f"\n✓ Saved streak_ablation.csv, lr_coefficients.csv, streak_profile.csv to {RESULTS_DIR}")


if __name__ == '__main__':
    main()
