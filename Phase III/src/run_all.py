"""
NBA Basketball Game Outcome Prediction - Run All Models
Phase 3: Runs every model script, scores two reference baselines, and writes
the comparison table (results/model_comparison.csv).

Usage:
    python run_all.py              # run every model, then compare
    python run_all.py --compare    # only rebuild the table from saved results
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS_DIR, TARGET, evaluate, load_splits, save_predictions

SRC_DIR = Path(__file__).resolve().parent
MODEL_SCRIPTS = [
    'model_logistic_regression.py',
    'model_naive_bayes.py',
    'model_lda.py',
    'model_knn.py',
    'model_svm_linear.py',
    'model_svm_rbf.py',
    'model_decision_tree.py',
    'model_random_forest.py',
    'model_adaboost.py',
    'model_xgboost.py',
]


def run_models():
    for script in MODEL_SCRIPTS:
        subprocess.run([sys.executable, script], cwd=SRC_DIR, check=True)


def baselines():
    """Always-home and Elo-favourite reference points (no training involved)."""
    train, val, test = load_splits()
    rows = []
    for name, slug, prob_fn in [
        ('Baseline: always home', 'baseline_home', lambda df: np.full(len(df), 0.999)),
        ('Baseline: Elo favourite', 'baseline_elo',
         lambda df: 1 / (1 + 10 ** (-(df['elo_diff'] + 100) / 400))),
    ]:
        row = {'model': name, 'slug': slug}
        for split, df in [('val', val), ('test', test)]:
            prob = np.asarray(prob_fn(df), dtype=float)
            row[split] = evaluate(df[TARGET], prob)
            save_predictions(slug, split, df, prob)
        rows.append(row)
    return rows


def compare():
    results = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob('*.json'))
               if p.stem != 'top3_analysis']
    results += baselines()

    table = []
    for r in results:
        row = {'model': r['model']}
        if 'cv_roc_auc_mean' in r:
            row['cv_auc'] = r['cv_roc_auc_mean']
            row['cv_auc_std'] = r['cv_roc_auc_std']
            row['train_acc'] = r['train']['accuracy']
            row['teams'] = 'yes' if r['uses_team_onehot'] else 'no'
            row['tune_s'] = r['tune_seconds']
        for split in ('val', 'test'):
            for metric in ('accuracy', 'f1', 'roc_auc', 'log_loss', 'brier'):
                row[f'{split}_{metric}'] = r[split][metric]
        table.append(row)

    df = pd.DataFrame(table).sort_values('test_roc_auc', ascending=False)
    df.to_csv(RESULTS_DIR / 'model_comparison.csv', index=False)

    cols = ['model', 'cv_auc', 'cv_auc_std', 'train_acc', 'val_accuracy', 'val_roc_auc',
            'test_accuracy', 'test_f1', 'test_roc_auc', 'test_log_loss', 'test_brier', 'teams']
    print("\n" + "=" * 80)
    print("MODEL COMPARISON (sorted by test ROC-AUC)")
    print("=" * 80)
    print(df[cols].to_string(index=False, float_format=lambda x: f'{x:.4f}', na_rep='-'))
    print(f"\n✓ Saved {RESULTS_DIR / 'model_comparison.csv'}")


if __name__ == '__main__':
    if '--compare' not in sys.argv:
        run_models()
    compare()
