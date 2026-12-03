"""
NBA Basketball Game Outcome Prediction - Top-3 Comparative Analysis
Phase 3: Where the best models differ, and how much of it is noise

The top 3 models are chosen by cross-validated ROC-AUC on the training seasons
(evidence available before the test set is touched). The best non-linear model
and the Elo-favourite baseline are carried along as reference points.

Analyses:
1. Bootstrap 95% confidence intervals on the test seasons
2. Paired significance tests: McNemar (accuracy) and paired bootstrap (AUC)
3. Cross-validation fold variability
4. Per-season and regular-season vs playoff performance
5. Training-window sensitivity (how much history helps)
6. Random-seed variability
7. Calibration, ROC and comparison figures
"""

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import TimeSeriesSplit

from common import (FEATURES, MODEL_DIR, PHASE_DIR, PRED_DIR, RESULTS_DIR, TARGET,
                    evaluate, load_splits)

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = PHASE_DIR / 'figures'
N_BOOT = 2000
N_SEEDS = 10
WINDOWS = [2, 4, 6, 8, 11]   # most recent N seasons of train + val used for fitting
NONLINEAR = {'svm_rbf', 'decision_tree', 'random_forest', 'adaboost', 'xgboost', 'knn'}
rng = np.random.default_rng(0)

print("=" * 80)
print("NBA PHASE 3 - TOP-3 COMPARATIVE ANALYSIS")
print("=" * 80)

# ============================================================================
# SELECT TOP 3
# ============================================================================

results = {p.stem: json.loads(p.read_text()) for p in RESULTS_DIR.glob('*.json')
           if p.stem not in ('top3_analysis',)}
ranked = sorted(results, key=lambda s: results[s]['cv_roc_auc_mean'], reverse=True)
top3 = ranked[:3]
reference = next(s for s in ranked if s in NONLINEAR)
compared = top3 + [reference, 'baseline_elo']
names = {s: results[s]['model'] for s in results}
names['baseline_elo'] = 'Elo favourite'

print("\n[STEP 1] Ranking by cross-validated ROC-AUC (training seasons only)...")
for i, s in enumerate(ranked, 1):
    tag = ' <- top 3' if s in top3 else (' <- non-linear reference' if s == reference else '')
    print(f"  {i:2d}. {names[s]:30s} {results[s]['cv_roc_auc_mean']:.4f} "
          f"± {results[s]['cv_roc_auc_std']:.4f}{tag}")

train, val, test = load_splits()
full = pd.concat([train, val], ignore_index=True)
preds = {s: pd.read_csv(PRED_DIR / f'{s}_test.csv') for s in compared}
y_test = test[TARGET].to_numpy()
analysis = {'top3': top3, 'reference': reference, 'ranking_cv_auc': ranked}

# ============================================================================
# 1. BOOTSTRAP CONFIDENCE INTERVALS (test seasons)
# ============================================================================

print(f"\n[STEP 2] Bootstrap 95% CIs on {len(test):,} test games ({N_BOOT} resamples)...")
boot_idx = rng.integers(0, len(test), size=(N_BOOT, len(test)))
boot = {}
for s in compared:
    prob = preds[s]['prob_home_win'].to_numpy()
    correct = (preds[s]['y_pred'].to_numpy() == y_test)
    accs = correct[boot_idx].mean(axis=1)
    aucs = np.array([roc_auc_score(y_test[i], prob[i]) for i in boot_idx])
    boot[s] = {'acc': accs, 'auc': aucs}
    analysis.setdefault('bootstrap', {})[s] = {
        'accuracy': [float(correct.mean()), *map(float, np.percentile(accs, [2.5, 97.5]))],
        'roc_auc': [float(roc_auc_score(y_test, prob)), *map(float, np.percentile(aucs, [2.5, 97.5]))],
    }
    a, auc = analysis['bootstrap'][s]['accuracy'], analysis['bootstrap'][s]['roc_auc']
    print(f"  {names[s]:30s} acc {a[0]:.4f} [{a[1]:.4f}, {a[2]:.4f}]  "
          f"AUC {auc[0]:.4f} [{auc[1]:.4f}, {auc[2]:.4f}]")

# ============================================================================
# 2. PAIRED SIGNIFICANCE TESTS
# ============================================================================

print("\n[STEP 3] Paired tests vs the #1 model (McNemar exact; paired bootstrap AUC)...")
best = top3[0]
best_correct = preds[best]['y_pred'].to_numpy() == y_test
for s in compared[1:]:
    other_correct = preds[s]['y_pred'].to_numpy() == y_test
    b = int((best_correct & ~other_correct).sum())   # best right, other wrong
    c = int((~best_correct & other_correct).sum())
    p_mcnemar = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    diff = boot[best]['auc'] - boot[s]['auc']
    p_auc = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    ci = np.percentile(diff, [2.5, 97.5])
    analysis.setdefault('paired_tests', {})[s] = {
        'disagreements_best_right': b, 'disagreements_other_right': c,
        'mcnemar_p': float(p_mcnemar), 'auc_diff_ci': [float(ci[0]), float(ci[1])],
        'auc_diff_p': p_auc,
    }
    print(f"  {names[best]} vs {names[s]:28s} McNemar b={b:3d} c={c:3d} p={p_mcnemar:.3f} | "
          f"ΔAUC 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}] p={p_auc:.3f}")

# Agreement between the top 3 picks
pick = np.column_stack([preds[s]['y_pred'] for s in top3])
analysis['top3_full_agreement'] = float((pick == pick[:, [0]]).all(axis=1).mean())
print(f"  top 3 make the identical pick on {analysis['top3_full_agreement']:.1%} of test games")

# ============================================================================
# 3. CROSS-VALIDATION FOLD VARIABILITY
# ============================================================================

print("\n[STEP 4] Cross-validation fold variability (ROC-AUC per fold)...")
fold_edges = list(TimeSeriesSplit(n_splits=5).split(train))
fold_periods = [f"{train['game_date'].iloc[te[0]]:%Y-%m}..{train['game_date'].iloc[te[-1]]:%Y-%m}"
                for _, te in fold_edges]
fold_home = [float(train[TARGET].iloc[te].mean()) for _, te in fold_edges]
analysis['cv_folds'] = {'periods': fold_periods, 'home_win_rate': fold_home,
                        'auc': {s: results[s]['cv_roc_auc_folds'] for s in ranked}}
print("  fold periods: " + ' | '.join(fold_periods))
print("  home win %:   " + ' | '.join(f'{h:.3f}' for h in fold_home))
for s in top3 + [reference]:
    print(f"  {names[s]:30s} " + '  '.join(f'{v:.3f}' for v in results[s]['cv_roc_auc_folds']))

# ============================================================================
# 4. PER-SEASON AND PLAYOFF BREAKDOWN
# ============================================================================

print("\n[STEP 5] Per-season and regular-season vs playoff performance...")
season_rows = []
for s in compared:
    both = pd.concat([pd.read_csv(PRED_DIR / f'{s}_val.csv'), preds[s]])
    both = both.merge(pd.concat([val, test])[['game_id', 'is_playoffs']], on='game_id')
    for season, g in both.groupby('season'):
        season_rows.append({'model': names[s], 'season': f'{season}-{(season + 1) % 100:02d}',
                            'split': 'val' if season in (2019, 2020) else 'test',
                            'accuracy': (g['y_pred'] == g['y_true']).mean(),
                            'roc_auc': roc_auc_score(g['y_true'], g['prob_home_win']),
                            'home_win_rate': g['y_true'].mean(), 'games': len(g)})
    t = both[both['season'] >= 2021]
    for flag, g in t.groupby('is_playoffs'):
        season_rows.append({'model': names[s], 'season': 'playoffs' if flag else 'regular',
                            'split': 'test', 'accuracy': (g['y_pred'] == g['y_true']).mean(),
                            'roc_auc': roc_auc_score(g['y_true'], g['prob_home_win']),
                            'home_win_rate': g['y_true'].mean(), 'games': len(g)})
seasons = pd.DataFrame(season_rows)
seasons.to_csv(RESULTS_DIR / 'top3_by_season.csv', index=False)
print(seasons.pivot_table(index='model', columns='season', values='accuracy')
      .to_string(float_format=lambda x: f'{x:.3f}'))
print("  home win rate: " + ', '.join(
    f"{r.season} {r.home_win_rate:.3f} ({r.games})"
    for r in seasons[seasons['model'] == names[best]].itertuples()))


# ============================================================================
# 5. TRAINING-WINDOW SENSITIVITY
# ============================================================================

def fit(slug, X, y, seed=None):
    cfg = joblib.load(MODEL_DIR / f'{slug}.joblib')
    model = clone(cfg['pipeline'])
    if seed is not None:
        model.set_params(**{k: seed for k in model.get_params() if k.endswith('random_state')})
    if cfg['calibrate']:
        model = CalibratedClassifierCV(model, method='sigmoid', cv=TimeSeriesSplit(n_splits=3))
    return model.fit(X, y)


print("\n[STEP 6] Training-window sensitivity (fit on the most recent N seasons, test 2021-23)...")
last_season = full['season'].max()
window_rows = []
for s in top3 + [reference]:
    for n in WINDOWS:
        part = full[full['season'] > last_season - n]
        prob = fit(s, part[FEATURES], part[TARGET]).predict_proba(test[FEATURES])[:, 1]
        m = evaluate(y_test, prob)
        window_rows.append({'model': names[s], 'seasons': n, 'games': len(part),
                            'accuracy': m['accuracy'], 'roc_auc': m['roc_auc']})
windows = pd.DataFrame(window_rows)
windows.to_csv(RESULTS_DIR / 'top3_training_window.csv', index=False)
print(windows.pivot_table(index='model', columns='seasons', values='roc_auc')
      .to_string(float_format=lambda x: f'{x:.4f}'))

# ============================================================================
# 6. RANDOM-SEED VARIABILITY
# ============================================================================

print(f"\n[STEP 7] Random-seed variability ({N_SEEDS} seeds, fit on train + val)...")
# The top 3 may all be deterministic, so the stochastic ensembles are included for contrast
seed_models = top3 + [reference] + [s for s in ('xgboost', 'random_forest')
                                    if s not in top3 + [reference]
                                    and (MODEL_DIR / f'{s}.joblib').exists()]
seed_rows = []
for s in seed_models:
    for seed in range(N_SEEDS):
        prob = fit(s, full[FEATURES], full[TARGET], seed=seed).predict_proba(test[FEATURES])[:, 1]
        m = evaluate(y_test, prob)
        seed_rows.append({'model': names[s], 'seed': seed,
                          'accuracy': m['accuracy'], 'roc_auc': m['roc_auc']})
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(RESULTS_DIR / 'top3_seed_variability.csv', index=False)
seed_summary = seeds.groupby('model')[['accuracy', 'roc_auc']].agg(['mean', 'std'])
print(seed_summary.to_string(float_format=lambda x: f'{x:.4f}'))
analysis['seed_variability'] = {
    m: {'accuracy_std': float(g['accuracy'].std()), 'roc_auc_std': float(g['roc_auc'].std())}
    for m, g in seeds.groupby('model')}

# ============================================================================
# 7. FIGURES
# ============================================================================

print("\n[STEP 8] Writing figures...")
FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
colors = dict(zip(compared, ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#7f7f7f']))


def save(fig, name):
    fig.savefig(FIG_DIR / f'{name}.pdf')
    fig.savefig(FIG_DIR / f'{name}.png')
    plt.close(fig)


# All models: test accuracy and AUC
comp = pd.read_csv(RESULTS_DIR / 'model_comparison.csv').sort_values('test_roc_auc')
fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
for ax, metric, label in [(axes[0], 'test_accuracy', 'Test accuracy'),
                          (axes[1], 'test_roc_auc', 'Test ROC-AUC')]:
    bar_colors = ['#7f7f7f' if m.startswith('Baseline') else '#1f77b4' for m in comp['model']]
    ax.barh(comp['model'], comp[metric], color=bar_colors)
    ax.set_xlim(0.45, 0.72)
    ax.set_xlabel(label)
    for y, v in enumerate(comp[metric]):
        ax.text(v + 0.003, y, f'{v:.3f}', va='center', fontsize=7)
save(fig, 'all_models_test')

# ROC curves
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for s in compared:
    fpr, tpr, _ = roc_curve(y_test, preds[s]['prob_home_win'])
    ax.plot(fpr, tpr, color=colors[s], lw=1.2,
            label=f"{names[s]} ({analysis['bootstrap'][s]['roc_auc'][0]:.3f})")
ax.plot([0, 1], [0, 1], 'k:', lw=0.8)
ax.set_xlabel('False positive rate')
ax.set_ylabel('True positive rate')
ax.legend(fontsize=6.5, loc='lower right')
save(fig, 'top3_roc')

# Calibration
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for s in compared:
    frac, mean_pred = calibration_curve(y_test, preds[s]['prob_home_win'], n_bins=10,
                                        strategy='quantile')
    ax.plot(mean_pred, frac, 'o-', ms=3, color=colors[s], lw=1, label=names[s])
ax.plot([0, 1], [0, 1], 'k:', lw=0.8)
ax.set_xlabel('Predicted P(home win)')
ax.set_ylabel('Observed home win rate')
ax.legend(fontsize=6.5, loc='upper left')
save(fig, 'top3_calibration')

# Cross-validation folds
fig, ax = plt.subplots(figsize=(3.6, 3))
for s in ranked:
    is_main = s in top3 or s == reference
    ax.plot(range(1, 6), results[s]['cv_roc_auc_folds'], marker='o', ms=3,
            lw=1.4 if is_main else 0.6, alpha=1 if is_main else 0.35,
            color=colors.get(s, '#999999'), label=names[s] if is_main else None)
ax.set_xticks(range(1, 6), [p.replace('..', '\n') for p in fold_periods], fontsize=6)
ax.set_ylabel('Fold ROC-AUC')
ax.legend(fontsize=6.5)
save(fig, 'cv_fold_variability')

# Per-season accuracy with home win rate
by_season = seasons[~seasons['season'].isin(['regular', 'playoffs'])]
fig, ax = plt.subplots(figsize=(3.6, 3))
for s in compared:
    g = by_season[by_season['model'] == names[s]]
    ax.plot(g['season'], g['accuracy'], marker='o', ms=3, color=colors[s], label=names[s])
hw = by_season[by_season['model'] == names[best]]
ax.plot(hw['season'], hw['home_win_rate'], 'k--', lw=0.8, label='Home win rate')
ax.axvline(1.5, color='#bbbbbb', lw=0.8)
ax.text(0.5, ax.get_ylim()[1], 'val', ha='center', va='bottom', fontsize=7)
ax.text(2.5, ax.get_ylim()[1], 'test', ha='center', va='bottom', fontsize=7)
ax.set_ylabel('Accuracy')
ax.legend(fontsize=6)
save(fig, 'top3_by_season')

# Training window
fig, ax = plt.subplots(figsize=(3.4, 3))
for s in top3 + [reference]:
    g = windows[windows['model'] == names[s]]
    ax.plot(g['seasons'], g['roc_auc'], marker='o', ms=3, color=colors[s], label=names[s])
ax.set_xlabel('Seasons of history used for fitting')
ax.set_ylabel('Test ROC-AUC')
ax.legend(fontsize=6.5)
save(fig, 'top3_training_window')

(RESULTS_DIR / 'top3_analysis.json').write_text(json.dumps(analysis, indent=2))
print(f"✓ Figures in {FIG_DIR}")
print(f"✓ Summary in {RESULTS_DIR / 'top3_analysis.json'}")
