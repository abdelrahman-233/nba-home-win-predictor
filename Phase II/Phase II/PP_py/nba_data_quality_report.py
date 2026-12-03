"""
NBA Basketball Game Outcome Prediction - Data Quality Report
Phase 2: Comprehensive data cleaning and quality assessment
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime

print("=" * 80)
print("NBA DATA QUALITY REPORT & FINAL CLEANING")
print("=" * 80)

# Load raw data
raw_file = "/tmp/claude-0/-home-claude/3c9e4279-e096-58d6-8a7d-68e536a1843d/scratchpad/nba_final_features_raw.csv"
df = pd.read_csv(raw_file)
df['game_date'] = pd.to_datetime(df['game_date'])

print(f"\n[INITIAL] Dataset shape: {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Missing value percentage: {df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.2f}%")

# Identify which columns have NaN
nan_cols = df.columns[df.isnull().any()].tolist()
print(f"\nColumns with missing values ({len(nan_cols)}):")
for col in nan_cols:
    nan_count = df[col].isnull().sum()
    nan_pct = nan_count / len(df) * 100
    print(f"  {col}: {nan_count} ({nan_pct:.1f}%)")

# ============================================================================
# STRATEGY: Handle NaN values from rolling statistics
# ============================================================================

print("\n" + "=" * 80)
print("NaN VALUE HANDLING")
print("=" * 80)

print("\nApproach: Forward fill within each team, then backward fill")

df_clean = df.copy()

# Forward fill for rolling statistics (each team separately)
# This uses the last available value within each team
for col in nan_cols:
    # Get team id columns
    if 'home_rolling' in col:
        team_col = 'team_id_home'
    elif 'away_rolling' in col:
        team_col = 'team_id_away'
    else:
        # For non-team-specific columns, skip
        continue

    # Forward fill within each team
    df_clean[col] = df_clean.groupby(team_col)[col].fillna(method='ffill')

# Backward fill any remaining NaN (first games of season)
df_clean = df_clean.bfill()
df_clean = df_clean.ffill()

# Final check
remaining_nans = df_clean.isnull().sum().sum()
print(f"\nAfter filling: {remaining_nans} NaN values remaining")

if remaining_nans > 0:
    print("Remaining NaN columns:")
    for col in df_clean.columns:
        if df_clean[col].isnull().any():
            print(f"  {col}: {df_clean[col].isnull().sum()}")

    # Drop rows with remaining NaN
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna()
    dropped_rows = initial_rows - len(df_clean)
    print(f"\nDropped {dropped_rows} rows with remaining NaN ({dropped_rows/initial_rows*100:.2f}%)")

print(f"Final shape: {df_clean.shape}")
print(f"Final NaN count: {df_clean.isnull().sum().sum()}")

# ============================================================================
# DATA QUALITY ASSESSMENT
# ============================================================================

print("\n" + "=" * 80)
print("DATA QUALITY ASSESSMENT")
print("=" * 80)

# Select feature columns (exclude metadata)
feature_cols = [col for col in df_clean.columns if col not in
               ['game_date', 'season', 'era', 'data_split', 'home_team_win']]

print(f"\nFeature statistics ({len(feature_cols)} features):")

# Basic statistics
X = df_clean[feature_cols]
print(f"\nNumerical summary:")
print(f"  Mean: {X.mean().mean():.4f}")
print(f"  Std: {X.std().mean():.4f}")
print(f"  Min: {X.min().min():.4f}")
print(f"  Max: {X.max().max():.4f}")

# Check for outliers (>3 std from mean)
z_scores = np.abs((X - X.mean()) / X.std())
outlier_rows = (z_scores > 3).any(axis=1)
outlier_count = outlier_rows.sum()
print(f"\nOutliers (>3 std from mean): {outlier_count} rows ({outlier_count/len(df_clean)*100:.2f}%)")

# Check for infinite values
inf_count = np.isinf(X).sum().sum()
print(f"Infinite values: {inf_count}")

# Check feature distributions
print(f"\nFeature distribution summary:")
print(f"  Positive skew: {(X.skew() > 0.5).sum()} features")
print(f"  Negative skew: {(X.skew() < -0.5).sum()} features")
print(f"  High kurtosis (>3): {(X.kurtosis() > 3).sum()} features")

# ============================================================================
# TARGET VARIABLE ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("TARGET VARIABLE ANALYSIS")
print("=" * 80)

print(f"\nClass distribution (overall):")
print(f"  Home team wins: {(df_clean['home_team_win'] == 1).sum()} ({(df_clean['home_team_win'] == 1).mean()*100:.1f}%)")
print(f"  Away team wins: {(df_clean['home_team_win'] == 0).sum()} ({(df_clean['home_team_win'] == 0).mean()*100:.1f}%)")

print(f"\nClass distribution by data split:")
for split in ['train', 'val', 'test']:
    split_data = df_clean[df_clean['data_split'] == split]
    if len(split_data) > 0:
        win_rate = split_data['home_team_win'].mean()
        print(f"  {split}: {(split_data['home_team_win'] == 1).sum()} wins ({win_rate*100:.1f}%)")

print(f"\nClass distribution by era:")
for era in sorted(df_clean['era'].unique()):
    era_data = df_clean[df_clean['era'] == era]
    if len(era_data) > 0:
        win_rate = era_data['home_team_win'].mean()
        print(f"  {era}: {(era_data['home_team_win'] == 1).sum()} wins ({win_rate*100:.1f}%)")

# ============================================================================
# TRAIN/VAL/TEST SPLIT ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("TRAIN/VAL/TEST SPLIT ANALYSIS")
print("=" * 80)

for split in ['train', 'val', 'test']:
    split_data = df_clean[df_clean['data_split'] == split]
    if len(split_data) > 0:
        print(f"\n{split.upper()} SET:")
        print(f"  Samples: {len(split_data)}")
        print(f"  Date range: {split_data['game_date'].min().date()} to {split_data['game_date'].max().date()}")
        print(f"  Seasons: {split_data['season'].min()}-{split_data['season'].max()}")
        print(f"  Home win rate: {split_data['home_team_win'].mean():.3f}")
        print(f"  Eras:")
        for era in sorted(split_data['era'].unique()):
            era_count = (split_data['era'] == era).sum()
            print(f"    {era}: {era_count}")

# ============================================================================
# FEATURE CORRELATION ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("FEATURE CORRELATION WITH TARGET")
print("=" * 80)

# Calculate correlation with target
correlations = X.corrwith(df_clean['home_team_win']).sort_values(ascending=False)

print(f"\nTop 15 positively correlated features:")
for i, (feat, corr) in enumerate(correlations.head(15).items(), 1):
    print(f"  {i:2d}. {feat:<40} {corr:>7.4f}")

print(f"\nTop 15 negatively correlated features:")
for i, (feat, corr) in enumerate(correlations.tail(15).items(), 1):
    print(f"  {i:2d}. {feat:<40} {corr:>7.4f}")

# ============================================================================
# SCALING CHECK
# ============================================================================

print("\n" + "=" * 80)
print("FEATURE SCALING ANALYSIS")
print("=" * 80)

print(f"\nFeature scale ranges (min to max):")
feature_ranges = X.max() - X.min()
print(f"  Min range: {feature_ranges.min():.6f}")
print(f"  Max range: {feature_ranges.max():.6f}")
print(f"  Median range: {feature_ranges.median():.6f}")

# Check which features need scaling
print(f"\nFeatures with range > 1000:")
large_range_features = feature_ranges[feature_ranges > 1000].sort_values(ascending=False)
for feat, rng in large_range_features.head(10).items():
    print(f"  {feat:<40} {rng:>12.2f}")

# ============================================================================
# SAVE CLEANED DATA
# ============================================================================

print("\n" + "=" * 80)
print("SAVING CLEANED DATASETS")
print("=" * 80)

output_dir = "/tmp/claude-0/-home-claude/3c9e4279-e096-58d6-8a7d-68e536a1843d/scratchpad/"

# Save cleaned data
output_file_clean = output_dir + "nba_final_cleaned.csv"
df_clean.to_csv(output_file_clean, index=False)
print(f"✓ Saved cleaned dataset: {output_file_clean}")

# Save by split
for split in ['train', 'val', 'test']:
    split_data = df_clean[df_clean['data_split'] == split]
    if len(split_data) > 0:
        output_file_split = output_dir + f"nba_{split}_set.csv"
        split_data.to_csv(output_file_split, index=False)
        print(f"✓ Saved {split} set: {output_file_split} ({len(split_data)} samples)")

# ============================================================================
# GENERATE SUMMARY REPORT
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY REPORT")
print("=" * 80)

summary = {
    'timestamp': str(datetime.now()),
    'dataset': {
        'total_games': len(df_clean),
        'total_features': len(feature_cols),
        'date_range': {
            'start': str(df_clean['game_date'].min().date()),
            'end': str(df_clean['game_date'].max().date())
        },
        'data_quality': {
            'missing_values': int(df_clean.isnull().sum().sum()),
            'infinite_values': int(np.isinf(X).sum().sum()),
            'outliers_3std': int(outlier_count)
        }
    },
    'class_balance': {
        'home_wins': int((df_clean['home_team_win'] == 1).sum()),
        'away_wins': int((df_clean['home_team_win'] == 0).sum()),
        'home_win_rate': float((df_clean['home_team_win'] == 1).mean())
    },
    'splits': {
        'train': {
            'samples': len(df_clean[df_clean['data_split'] == 'train']),
            'home_win_rate': float(df_clean[df_clean['data_split'] == 'train']['home_team_win'].mean()) if len(df_clean[df_clean['data_split'] == 'train']) > 0 else 0
        },
        'val': {
            'samples': len(df_clean[df_clean['data_split'] == 'val']),
            'home_win_rate': float(df_clean[df_clean['data_split'] == 'val']['home_team_win'].mean()) if len(df_clean[df_clean['data_split'] == 'val']) > 0 else 0
        },
        'test': {
            'samples': len(df_clean[df_clean['data_split'] == 'test']),
            'home_win_rate': float(df_clean[df_clean['data_split'] == 'test']['home_team_win'].mean()) if len(df_clean[df_clean['data_split'] == 'test']) > 0 else 0
        }
    }
}

# Save summary
summary_file = output_dir + "nba_data_quality_summary.json"
with open(summary_file, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"\n✓ Saved quality summary: {summary_file}")

print("\n" + "=" * 80)
print("DATA PREPARATION COMPLETE")
print("=" * 80)
print("\nFiles generated:")
print("  1. nba_final_cleaned.csv - Complete cleaned dataset")
print("  2. nba_train_set.csv - Training set (2010-2019)")
print("  3. nba_val_set.csv - Validation set (2020-2021)")
print("  4. nba_test_set.csv - Test set (2022-2023)")
print("  5. nba_data_quality_summary.json - Quality metrics")
print("\nReady for Phase 3: Model Training & Evaluation")
