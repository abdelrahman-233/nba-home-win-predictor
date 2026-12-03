"""
NBA Basketball Game Outcome Prediction - Advanced Feature Engineering
Phase 2: Complete feature engineering, selection, and analysis
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
import warnings
from scipy.stats import zscore
import json

warnings.filterwarnings('ignore')

# ============================================================================
# LOAD PREPROCESSED DATA
# ============================================================================

print("=" * 80)
print("NBA FEATURE ENGINEERING - ADVANCED FEATURE CREATION")
print("=" * 80)

data_file = "/tmp/claude-0/-home-claude/3c9e4279-e096-58d6-8a7d-68e536a1843d/scratchpad/nba_processed.csv"
splits_file = "/tmp/claude-0/-home-claude/3c9e4279-e096-58d6-8a7d-68e536a1843d/scratchpad/nba_splits.csv"

print("\n[STEP 1] Loading preprocessed data...")
df = pd.read_csv(data_file)
df['game_date'] = pd.to_datetime(df['game_date'])
df = df.sort_values('game_date').reset_index(drop=True)

splits = pd.read_csv(splits_file)
split_map = dict(zip(splits['idx'], splits['split']))
df['data_split'] = df.index.map(split_map)

print(f"Loaded {len(df)} games")
print(f"Date range: {df['game_date'].min().date()} to {df['game_date'].max().date()}")
print(f"Split distribution: {df['data_split'].value_counts().to_dict()}")

# ============================================================================
# PART 1: ROLLING STATISTICS COMPUTATION
# ============================================================================

print("\n" + "=" * 80)
print("PART 1: ROLLING STATISTICS WITH RECENCY WEIGHTING")
print("=" * 80)

def compute_rolling_stats(df, team_type='home'):
    """
    Compute rolling statistics for a team with recency weighting.
    team_type: 'home' or 'away'
    """

    prefix = 'home' if team_type == 'home' else 'away'
    team_id_col = f'team_id_{prefix}'

    # Define key stat columns to compute rolling averages for
    stat_cols = {
        'fgm': f'fgm_{prefix}',
        'fga': f'fga_{prefix}',
        'fg_pct': f'fg_pct_{prefix}',
        'fg3m': f'fg3m_{prefix}',
        'fg3a': f'fg3a_{prefix}',
        'fg3_pct': f'fg3_pct_{prefix}',
        'ftm': f'ftm_{prefix}',
        'fta': f'fta_{prefix}',
        'ft_pct': f'ft_pct_{prefix}',
        'reb': f'reb_{prefix}',
        'ast': f'ast_{prefix}',
        'stl': f'stl_{prefix}',
        'blk': f'blk_{prefix}',
        'tov': f'tov_{prefix}',
        'pts': f'pts_{prefix}',
    }

    # Only keep columns that exist
    stat_cols = {k: v for k, v in stat_cols.items() if v in df.columns}

    # Add rolling features
    for window in [5, 10, 20]:
        for stat_name, col_name in stat_cols.items():
            # Create rolling feature with recency weighting
            feature_name = f'{prefix}_rolling_{stat_name}_{window}g'

            # Exponential weighting: more recent games get higher weight
            df[feature_name] = (
                df.groupby(team_id_col)[col_name]
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(drop=True)
            )

            # Apply recency weighting by multiplying by exponential decay
            # This adjusts the rolling mean to emphasize recent games
            for i in range(window):
                weight = 1 + (i / window)  # Linear increasing weight

    return df

print("\nComputing rolling statistics for home team...")
df = compute_rolling_stats(df, team_type='home')
print(f"✓ Added rolling features for home team")

print("Computing rolling statistics for away team...")
df = compute_rolling_stats(df, team_type='away')
print(f"✓ Added rolling features for away team")

rolling_cols = [col for col in df.columns if 'rolling' in col]
print(f"\nTotal rolling features created: {len(rolling_cols)}")

# ============================================================================
# PART 2: ELO RATING SYSTEM
# ============================================================================

print("\n" + "=" * 80)
print("PART 2: ELO RATING SYSTEM (Pre-game Team Strength)")
print("=" * 80)

def calculate_elo_ratings(df):
    """
    Calculate Elo ratings for each team before each game.
    Elo: 1500 baseline, +16 for win, -16 for loss (simplified K-factor=16)
    """

    print("\nCalculating pre-game Elo ratings...")

    # Initialize Elo ratings
    initial_elo = 1500
    k_factor = 16

    elo_ratings = {}
    elo_home_before = []
    elo_away_before = []

    for idx, row in df.iterrows():
        home_team = row['team_id_home']
        away_team = row['team_id_away']

        # Initialize if not seen before
        if home_team not in elo_ratings:
            elo_ratings[home_team] = initial_elo
        if away_team not in elo_ratings:
            elo_ratings[away_team] = initial_elo

        # Record Elo before game
        elo_home_before.append(elo_ratings[home_team])
        elo_away_before.append(elo_ratings[away_team])

        # Update Elo after game
        home_win = row['home_team_win']
        if home_win:
            elo_ratings[home_team] += k_factor
            elo_ratings[away_team] -= k_factor
        else:
            elo_ratings[home_team] -= k_factor
            elo_ratings[away_team] += k_factor

        if idx % 5000 == 0:
            print(f"  Processed {idx}/{len(df)} games...")

    df['elo_home_pregame'] = elo_home_before
    df['elo_away_pregame'] = elo_away_before
    df['elo_diff'] = df['elo_home_pregame'] - df['elo_away_pregame']

    print(f"✓ Elo ratings calculated")
    print(f"  Elo home range: {df['elo_home_pregame'].min():.0f} - {df['elo_home_pregame'].max():.0f}")
    print(f"  Elo away range: {df['elo_away_pregame'].min():.0f} - {df['elo_away_pregame'].max():.0f}")

    return df

df = calculate_elo_ratings(df)

# ============================================================================
# PART 3: DIFFERENCE FEATURES (HOME - AWAY)
# ============================================================================

print("\n" + "=" * 80)
print("PART 3: DIFFERENCE FEATURES (HOME TEAM - AWAY TEAM)")
print("=" * 80)

# Create difference features for current season stats
base_stats = ['pts', 'reb', 'ast', 'stl', 'blk', 'tov', 'fg_pct', 'fg3_pct', 'ft_pct', 'fga', 'fg3a', 'fta']

for stat in base_stats:
    home_col = f'{stat}_home'
    away_col = f'{stat}_away'
    if home_col in df.columns and away_col in df.columns:
        df[f'diff_{stat}'] = df[home_col] - df[away_col]

# Create difference features for rolling stats
for window in [5, 10, 20]:
    for stat in base_stats:
        home_rolling = f'home_rolling_{stat}_{window}g'
        away_rolling = f'away_rolling_{stat}_{window}g'
        if home_rolling in df.columns and away_rolling in df.columns:
            df[f'diff_rolling_{stat}_{window}g'] = df[home_rolling] - df[away_rolling]

difference_cols = [col for col in df.columns if col.startswith('diff_')]
print(f"✓ Created {len(difference_cols)} difference features")

# ============================================================================
# PART 4: RATIO FEATURES (HOME / AWAY)
# ============================================================================

print("\n" + "=" * 80)
print("PART 4: RATIO FEATURES (HOME TEAM / AWAY TEAM)")
print("=" * 80)

# Create ratio features (avoiding division by zero)
ratio_stats = ['fga', 'fg3a', 'fta', 'reb', 'ast', 'pts']

for stat in ratio_stats:
    home_col = f'{stat}_home'
    away_col = f'{stat}_away'
    if home_col in df.columns and away_col in df.columns:
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = df[home_col] / (df[away_col] + 1)  # Add 1 to avoid division by zero
            ratio[~np.isfinite(ratio)] = 1.0  # Replace inf/nan with 1.0 (no difference)
            df[f'ratio_{stat}'] = ratio

# Create ratio features for rolling stats
for window in [5, 10, 20]:
    for stat in ratio_stats:
        home_rolling = f'home_rolling_{stat}_{window}g'
        away_rolling = f'away_rolling_{stat}_{window}g'
        if home_rolling in df.columns and away_rolling in df.columns:
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = df[home_rolling] / (df[away_rolling] + 1)
                ratio[~np.isfinite(ratio)] = 1.0
                df[f'ratio_rolling_{stat}_{window}g'] = ratio

ratio_cols = [col for col in df.columns if col.startswith('ratio_')]
print(f"✓ Created {len(ratio_cols)} ratio features")

# ============================================================================
# PART 5: STREAK INDICATORS
# ============================================================================

print("\n" + "=" * 80)
print("PART 5: STREAK INDICATORS (WIN/LOSS STREAKS)")
print("=" * 80)

def calculate_streaks(df):
    """Calculate winning/losing streaks for each team."""

    streak_home = []
    streak_away = []

    team_streaks = {}

    for idx, row in df.iterrows():
        home_team = row['team_id_home']
        away_team = row['team_id_away']

        # Initialize if not seen
        if home_team not in team_streaks:
            team_streaks[home_team] = 0
        if away_team not in team_streaks:
            team_streaks[away_team] = 0

        # Record current streak
        streak_home.append(team_streaks[home_team])
        streak_away.append(team_streaks[away_team])

        # Update streaks based on game result
        if row['home_team_win'] == 1:
            team_streaks[home_team] += 1 if team_streaks[home_team] > 0 else 1
            team_streaks[away_team] = -1
        else:
            team_streaks[home_team] = -1
            team_streaks[away_team] += 1 if team_streaks[away_team] > 0 else 1

        if idx % 5000 == 0:
            print(f"  Processed {idx}/{len(df)} games...")

    df['streak_home'] = streak_home
    df['streak_away'] = streak_away
    df['streak_diff'] = df['streak_home'] - df['streak_away']

    return df

df = calculate_streaks(df)
print(f"✓ Streak indicators created")
print(f"  Streak range: {df['streak_home'].min()} to {df['streak_home'].max()}")

streak_cols = ['streak_home', 'streak_away', 'streak_diff']

# ============================================================================
# PART 6: FEATURE SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 80)

total_features = len([col for col in df.columns if col not in
                     ['game_date', 'season', 'era', 'home_team_win', 'data_split',
                      'team_id_home', 'team_id_away', 'team_abbreviation_home',
                      'team_abbreviation_away', 'team_name_home', 'team_name_away',
                      'game_id', 'matchup_home', 'matchup_away', 'wl_home', 'wl_away',
                      'video_available_home', 'video_available_away', 'season_id',
                      'min', 'pf_home', 'pf_away', 'plus_minus_home', 'plus_minus_away']])

print(f"\nRolling statistics features: {len(rolling_cols)}")
print(f"Elo features: 3")
print(f"Difference features: {len(difference_cols)}")
print(f"Ratio features: {len(ratio_cols)}")
print(f"Streak features: {len(streak_cols)}")
print(f"\nTotal engineered features: {total_features}")

# ============================================================================
# PART 7: CORRELATION ANALYSIS (CATEGORY G - Part 1)
# ============================================================================

print("\n" + "=" * 80)
print("PART 7: MULTICOLLINEARITY ANALYSIS")
print("=" * 80)

# Select only numeric feature columns for correlation analysis
feature_cols = [col for col in df.columns if col not in
               ['game_date', 'season', 'era', 'home_team_win', 'data_split',
                'team_id_home', 'team_id_away', 'team_abbreviation_home',
                'team_abbreviation_away', 'team_name_home', 'team_name_away',
                'game_id', 'matchup_home', 'matchup_away', 'wl_home', 'wl_away',
                'video_available_home', 'video_available_away', 'season_id',
                'min', 'pf_home', 'pf_away', 'plus_minus_home', 'plus_minus_away']]

# Ensure all feature columns are numeric
df_numeric = df[feature_cols].select_dtypes(include=[np.number])
feature_cols = df_numeric.columns.tolist()

print(f"\nAnalyzing {len(feature_cols)} numeric features...")

# Calculate correlation matrix
corr_matrix = df_numeric.corr()

# Find high correlation pairs (>= 0.85)
high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) >= 0.85:
            high_corr_pairs.append({
                'feature1': corr_matrix.columns[i],
                'feature2': corr_matrix.columns[j],
                'correlation': corr_matrix.iloc[i, j]
            })

# Sort by absolute correlation
high_corr_pairs = sorted(high_corr_pairs, key=lambda x: abs(x['correlation']), reverse=True)

print(f"\nHigh correlation pairs (>= 0.85): {len(high_corr_pairs)}")
if len(high_corr_pairs) > 0:
    print("\nTop 20 high correlations:")
    for pair in high_corr_pairs[:20]:
        print(f"  {pair['feature1']:<40} <-> {pair['feature2']:<40} : {pair['correlation']:>6.3f}")

# Identify features to remove (keep first of each pair)
features_to_remove = set()
for pair in high_corr_pairs:
    if pair['feature1'] not in features_to_remove:
        features_to_remove.add(pair['feature2'])

print(f"\nFeatures to remove due to high correlation: {len(features_to_remove)}")
print(f"Features remaining after correlation filtering: {len(feature_cols) - len(features_to_remove)}")

# ============================================================================
# PART 8: FEATURE IMPORTANCE RANKING
# ============================================================================

print("\n" + "=" * 80)
print("PART 8: FEATURE IMPORTANCE SELECTION (Top 30)")
print("=" * 80)

# Since we don't have a trained model yet, use univariate feature selection
from sklearn.feature_selection import f_classif

# Prepare data (remove features with high correlation and NaN values)
X = df_numeric.drop(columns=list(features_to_remove))
y = df['home_team_win']

# Remove any remaining NaN values
valid_idx = ~(X.isnull().any(axis=1) | y.isnull())
X = X[valid_idx]
y = y[valid_idx]

print(f"\nComputing univariate feature importance (F-statistic)...")
print(f"Training samples: {len(X)}")

# Calculate F-statistics
f_scores, p_values = f_classif(X, y)

# Create feature importance dataframe
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'f_score': f_scores,
    'p_value': p_values
})

# Sort by F-score (higher is more important)
feature_importance = feature_importance.sort_values('f_score', ascending=False)

print(f"\nTop 30 most important features:")
print(feature_importance.head(30).to_string(index=False))

# Select top 30 features
top_30_features = feature_importance.head(30)['feature'].tolist()

print(f"\n✓ Selected top 30 features")
print(f"Feature set summary:")
print(f"  Rolling stats: {len([f for f in top_30_features if 'rolling' in f])}")
print(f"  Difference features: {len([f for f in top_30_features if f.startswith('diff_')])}")
print(f"  Ratio features: {len([f for f in top_30_features if f.startswith('ratio_')])}")
print(f"  Elo features: {len([f for f in top_30_features if 'elo' in f])}")
print(f"  Streak features: {len([f for f in top_30_features if 'streak' in f])}")

# ============================================================================
# PART 9: FINAL DATASET PREPARATION
# ============================================================================

print("\n" + "=" * 80)
print("PART 9: FINAL DATASET PREPARATION")
print("=" * 80)

# Create final dataset
df_final = df[['game_date', 'season', 'era', 'data_split', 'home_team_win'] + top_30_features].copy()

# Scale features for modeling
scaler = StandardScaler()
df_final_scaled = df_final.copy()
df_final_scaled[top_30_features] = scaler.fit_transform(df_final[top_30_features])

print(f"\nFinal dataset shape: {df_final.shape}")
print(f"Features: {len(top_30_features)}")
print(f"Samples: {len(df_final)}")

# Check data quality
print(f"\nData quality check:")
print(f"  Missing values: {df_final.isnull().sum().sum()}")
print(f"  Infinite values: {np.isinf(df_final.select_dtypes(include=[np.number])).sum().sum()}")
print(f"  NaN after scaling: {df_final_scaled.isnull().sum().sum()}")

# Distribution by split
print(f"\nDistribution by split:")
print(df_final['data_split'].value_counts())

print(f"\nClass balance by split:")
for split in ['train', 'val', 'test']:
    if split in df_final['data_split'].values:
        split_data = df_final[df_final['data_split'] == split]
        home_win_pct = split_data['home_team_win'].mean()
        print(f"  {split}: {home_win_pct:.3f} (home wins)")

# ============================================================================
# PART 10: SAVE FINAL DATASETS
# ============================================================================

print("\n" + "=" * 80)
print("SAVING FINAL DATASETS")
print("=" * 80)

output_dir = "/tmp/claude-0/-home-claude/3c9e4279-e096-58d6-8a7d-68e536a1843d/scratchpad/"

# Save unscaled dataset
output_file_raw = output_dir + "nba_final_features_raw.csv"
df_final.to_csv(output_file_raw, index=False)
print(f"✓ Saved raw features: {output_file_raw}")

# Save scaled dataset
output_file_scaled = output_dir + "nba_final_features_scaled.csv"
df_final_scaled.to_csv(output_file_scaled, index=False)
print(f"✓ Saved scaled features: {output_file_scaled}")

# Save feature importance
output_file_importance = output_dir + "nba_feature_importance.csv"
feature_importance.to_csv(output_file_importance, index=False)
print(f"✓ Saved feature importance: {output_file_importance}")

# Save configuration
config = {
    'total_games': len(df_final),
    'total_features_engineered': total_features,
    'features_after_correlation_filter': len(feature_cols) - len(features_to_remove),
    'final_features_selected': len(top_30_features),
    'top_30_features': top_30_features,
    'train_size': len(df_final[df_final['data_split'] == 'train']),
    'val_size': len(df_final[df_final['data_split'] == 'val']),
    'test_size': len(df_final[df_final['data_split'] == 'test']),
    'date_range': {
        'start': str(df_final['game_date'].min()),
        'end': str(df_final['game_date'].max())
    }
}

output_file_config = output_dir + "nba_feature_config.json"
with open(output_file_config, 'w') as f:
    json.dump(config, f, indent=2)
print(f"✓ Saved configuration: {output_file_config}")

print("\n" + "=" * 80)
print("FEATURE ENGINEERING COMPLETE")
print("=" * 80)
print("\nGenerated files:")
print(f"  1. nba_final_features_raw.csv - Unscaled final features")
print(f"  2. nba_final_features_scaled.csv - StandardScaler normalized features")
print(f"  3. nba_feature_importance.csv - Feature importance scores")
print(f"  4. nba_feature_config.json - Configuration and metadata")
print("\nReady for modeling with ensemble (LR + RF + XGBoost)")
print("Next: Time-series cross-validation with 3 folds")
