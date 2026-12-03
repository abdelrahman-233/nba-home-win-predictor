"""
NBA Basketball Game Outcome Prediction - Pre-Game Feature Validation
Phase 3: Checks that the rebuilt feature set cannot see the game it predicts

1. Perturbation test: scramble the box score and result of every game on a
   date, rebuild all features, and confirm those games' own features are
   unchanged (while later games do change).
2. Data integrity: no missing values, one home and one away team per row.
3. Target correlation: no single feature should near-perfectly track the label.
4. Sanity baselines on the validation seasons.
"""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_features import BOX_STATS, OUT_DIR, build_features, load_games

PERTURB_DATES = ['2011-01-15', '2014-03-02', '2018-11-20', '2020-02-05', '2022-12-25']

print("=" * 80)
print("NBA PHASE 3 - PRE-GAME FEATURE VALIDATION")
print("=" * 80)

config = json.loads((OUT_DIR / 'nba_pregame_feature_config.json').read_text())
features = config['features']
data = pd.read_csv(OUT_DIR / 'nba_pregame_full.csv', parse_dates=['game_date'])
failures = []

# ============================================================================
# 1. PERTURBATION TEST
# ============================================================================

print("\n[CHECK 1] Perturbation test (a game's result must not move its own features)...")
games = load_games()
base, team_feats, _ = build_features(games, verbose=False)
check_cols = [c for c in base.columns
              if c.startswith(('elo_', 'home_', 'away_', 'diff_'))
              and c != 'home_team_win']
rng = np.random.default_rng(0)

for date in PERTURB_DATES:
    mask = games['game_date'] == pd.Timestamp(date)
    tampered = games.copy()
    for s in BOX_STATS:
        for venue in ('home', 'away'):
            col = f'{s}_{venue}'
            tampered.loc[mask, col] = tampered.loc[mask, col] * rng.uniform(0.5, 1.5, mask.sum())
    # Swap the score so every result on this date flips
    tampered.loc[mask, ['pts_home', 'pts_away']] = games.loc[mask, ['pts_away', 'pts_home']].values
    tampered.loc[mask, 'home_team_win'] = 1 - games.loc[mask, 'home_team_win']

    rebuilt, _, _ = build_features(tampered, verbose=False)
    a = base.set_index('game_id')[check_cols]
    b = rebuilt.set_index('game_id')[check_cols]
    same_day = games.loc[mask, 'game_id']
    own_changed = ~np.isclose(a.loc[same_day], b.loc[same_day], equal_nan=True)
    later = base.loc[base['game_date'] > pd.Timestamp(date), 'game_id']
    later_changed = (~np.isclose(a.loc[later], b.loc[later], equal_nan=True)).any(axis=1).sum()

    status = "PASS" if own_changed.sum() == 0 and later_changed > 0 else "FAIL"
    if status == "FAIL":
        failures.append(f"perturbation {date}")
    print(f"  {date}: {mask.sum():2d} games tampered | own features changed: "
          f"{int(own_changed.sum())} | later games affected: {later_changed:,}  [{status}]")

# ============================================================================
# 2. DATA INTEGRITY
# ============================================================================

print("\n[CHECK 2] Data integrity...")
n_missing = int(data[features].isna().sum().sum())
home_onehot = data[[c for c in config['team_features'] if c.startswith('home_team_')]].sum(axis=1)
away_onehot = data[[c for c in config['team_features'] if c.startswith('away_team_')]].sum(axis=1)
one_team_each = bool((home_onehot == 1).all() and (away_onehot == 1).all())
dupes = int(data['game_id'].duplicated().sum())
print(f"  missing values: {n_missing} | duplicate games: {dupes} | "
      f"exactly one home + one away team per row: {one_team_each}")
if n_missing or dupes or not one_team_each:
    failures.append("integrity")

# ============================================================================
# 3. TARGET CORRELATION (train only)
# ============================================================================

print("\n[CHECK 3] Strongest single-feature correlations with home_team_win (train)...")
train = data[data['data_split'] == 'train']
target_corr = (train[config['continuous_features']]
               .corrwith(train['home_team_win']).abs().sort_values(ascending=False))
for name, r in target_corr.head(8).items():
    print(f"  {name:32s} |r| = {r:.3f}")
if target_corr.iloc[0] > 0.6:
    failures.append("target correlation")
print(f"  (Phase 2's diff_pts had r = 0.842; anything near that would signal leakage)")

# ============================================================================
# 4. SANITY BASELINES (validation seasons)
# ============================================================================

print("\n[CHECK 4] Sanity baselines on validation seasons...")
val = data[data['data_split'] == 'val']
y_val = val['home_team_win']
always_home = (y_val == 1).mean()
elo_pick = ((val['elo_diff'] + 100 > 0).astype(int) == y_val).mean()  # +100 home-court
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
logreg.fit(train[features], train['home_team_win'])
logreg_acc = logreg.score(val[features], y_val)
print(f"  always pick home team : {always_home:.3f}")
print(f"  Elo favourite         : {elo_pick:.3f}")
print(f"  logistic regression   : {logreg_acc:.3f}  (all {len(features)} features)")
if logreg_acc > 0.80:
    failures.append("baseline suspiciously high")

print("\n" + "=" * 80)
print("ALL CHECKS PASSED" if not failures else f"FAILED: {', '.join(failures)}")
print("=" * 80)
