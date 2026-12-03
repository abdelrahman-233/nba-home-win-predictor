"""
NBA Basketball Game Outcome Prediction - Pre-Game Feature Rebuild
Phase 3: Leakage-free feature set for supervised model comparison

Every feature for a game is computed only from games played strictly before it,
so nothing from the predicted game's own box score reaches the model. This
replaces the Phase 2 top-30 set, whose features were the final box score of the
game being predicted (sign(diff_pts) == home_team_win on every row).

Feature groups:
- Elo ratings (margin-of-victory scaled, home-court bonus, season carry-over)
- Recency-weighted rolling form (EWMA, spans 5/10/20) and plain last-N form
- Win/loss streaks
- Rest and schedule (days of rest, back-to-backs, games in last 7 days)
- Season-to-date records (overall, home team at home, away team on the road)
- One-hot team identity for home and away team
- Playoff flag

Split by whole seasons: train 2010-11..2018-19, val 2019-20..2020-21,
test 2021-22..2022-23.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_GAME_FILE = PROJECT_ROOT / "data/basketball/csv/Using/game.csv"
OUT_DIR = PROJECT_ROOT / "Phase III/data"

HISTORY_START_SEASON = 2005   # warm-up seasons for rolling form
MODEL_START_SEASON = 2010
TRAIN_SEASONS = range(2010, 2019)   # 2010-11 .. 2018-19
VAL_SEASONS = range(2019, 2021)     # 2019-20 .. 2020-21
TEST_SEASONS = range(2021, 2023)    # 2021-22 .. 2022-23

# Elo parameters (FiveThirtyEight NBA model)
ELO_INIT = 1500
ELO_K = 20
ELO_HOME_ADV = 100
ELO_CARRY = 0.75          # fraction of rating kept at a new season
ELO_MEAN = 1505

EWM_SPANS = [5, 10, 20]
LAST_N = [5, 10]
SHRINK_GAMES = 5          # season-to-date win% prior: SHRINK_GAMES games at .500
CORR_THRESHOLD = 0.85

BOX_STATS = ['fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'oreb', 'dreb',
             'reb', 'ast', 'stl', 'blk', 'tov', 'pf', 'pts']

FORM_STATS = ['win', 'margin', 'off_rtg', 'def_rtg', 'net_rtg', 'efg',
              'opp_efg', 'tov_rate', 'orb_rate', 'ft_rate', 'fg3_rate']


def load_games(path=RAW_GAME_FILE):
    """Regular season and playoff games from game.csv, in chronological order."""
    games = pd.read_csv(path)
    games = games[games['season_type'].isin(['Regular Season', 'Playoffs'])].copy()
    games['game_date'] = pd.to_datetime(games['game_date'])
    games['season'] = games['season_id'].astype(str).str[-4:].astype(int)
    games['is_playoffs'] = (games['season_type'] == 'Playoffs').astype(int)
    games['home_team_win'] = (games['wl_home'] == 'W').astype(int)
    return games.sort_values(['game_date', 'game_id']).reset_index(drop=True)


def mov_multiplier(margin, elo_diff_winner):
    return ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)


def side(df, me, opp, is_home):
    out = pd.DataFrame({
        'game_id': df['game_id'],
        'game_date': df['game_date'],
        'season': df['season'],
        'team_id': df[f'team_id_{me}'],
        'is_home': is_home,
        'win': df['home_team_win'] if is_home else 1 - df['home_team_win'],
    })
    for s in BOX_STATS:
        out[s] = df[f'{s}_{me}'].values
        out[f'opp_{s}'] = df[f'{s}_{opp}'].values
    return out


def build_features(games, verbose=True):
    """
    Pre-game features for every game from MODEL_START_SEASON on.

    Returns (df, team_feats, team_cols). Each feature of a game depends only on
    games strictly before it.
    """
    log_print = print if verbose else (lambda *a, **k: None)
    games = games.copy()

    # ============================================================================
    # ELO RATINGS (full history, pre-game values only)
    # ============================================================================

    log_print("\n[STEP 2] Computing Elo ratings over full history...")
    ratings = {}
    last_season = {}
    elo_home_pre, elo_away_pre, elo_prob = [], [], []

    for row in games.itertuples(index=False):
        h, a, season = row.team_id_home, row.team_id_away, row.season
        for t in (h, a):
            if t not in ratings:
                ratings[t] = ELO_INIT
            elif last_season[t] != season:
                ratings[t] = ELO_CARRY * ratings[t] + (1 - ELO_CARRY) * ELO_MEAN
            last_season[t] = season

        rh, ra = ratings[h], ratings[a]
        expected_home = 1 / (1 + 10 ** (-(rh + ELO_HOME_ADV - ra) / 400))
        elo_home_pre.append(rh)
        elo_away_pre.append(ra)
        elo_prob.append(expected_home)

        # Update after recording the pre-game values
        margin = row.pts_home - row.pts_away
        home_won = row.home_team_win
        winner_diff = (rh + ELO_HOME_ADV - ra) if home_won else (ra - rh - ELO_HOME_ADV)
        shift = ELO_K * mov_multiplier(margin, winner_diff) * (home_won - expected_home)
        ratings[h] = rh + shift
        ratings[a] = ra - shift

    games['elo_home'] = elo_home_pre
    games['elo_away'] = elo_away_pre
    games['elo_diff'] = games['elo_home'] - games['elo_away']
    games['elo_home_win_prob'] = elo_prob
    log_print(f"✓ Elo computed for {len(games):,} games, {len(ratings)} franchises")

    # ============================================================================
    # TEAM-GAME LOG (one row per team per game)
    # ============================================================================

    log_print("\n[STEP 3] Building team-game log...")
    games = games[games['season'] >= HISTORY_START_SEASON].reset_index(drop=True)
    log = pd.concat([side(games, 'home', 'away', 1), side(games, 'away', 'home', 0)],
                    ignore_index=True)
    log = log.sort_values(['team_id', 'game_date', 'game_id']).reset_index(drop=True)

    # Per-game efficiency stats (Dean Oliver's four factors + ratings)
    poss = log['fga'] - log['oreb'] + log['tov'] + 0.44 * log['fta']
    opp_poss = log['opp_fga'] - log['opp_oreb'] + log['opp_tov'] + 0.44 * log['opp_fta']
    log['margin'] = log['pts'] - log['opp_pts']
    log['off_rtg'] = 100 * log['pts'] / poss
    log['def_rtg'] = 100 * log['opp_pts'] / opp_poss
    log['net_rtg'] = log['off_rtg'] - log['def_rtg']
    log['efg'] = (log['fgm'] + 0.5 * log['fg3m']) / log['fga']
    log['opp_efg'] = (log['opp_fgm'] + 0.5 * log['opp_fg3m']) / log['opp_fga']
    log['tov_rate'] = log['tov'] / poss
    log['orb_rate'] = log['oreb'] / (log['oreb'] + log['opp_dreb'])
    log['ft_rate'] = log['ftm'] / log['fga']
    log['fg3_rate'] = log['fg3a'] / log['fga']
    log_print(f"✓ {len(log):,} team-game rows")

    # ============================================================================
    # ROLLING FORM (shifted: only prior games)
    # ============================================================================

    log_print("\n[STEP 4] Computing recency-weighted rolling form...")
    grouped = log.groupby('team_id', sort=False)
    form_cols = []
    for stat in FORM_STATS:
        prior = grouped[stat].shift(1)   # value from the team's previous game
        prior_groups = prior.groupby(log['team_id'])
        for span in EWM_SPANS:
            col = f'ewm{span}_{stat}'
            log[col] = prior_groups.transform(lambda s: s.ewm(span=span, min_periods=1).mean())
            form_cols.append(col)

    prior_win = grouped['win'].shift(1)
    for n in LAST_N:
        col = f'last{n}_wins'
        log[col] = prior_win.groupby(log['team_id']).transform(
            lambda s: s.rolling(n, min_periods=1).sum())
        form_cols.append(col)

    # Signed streak before the game: +3 = won last three, -2 = lost last two
    streaks = []
    for _, wins in grouped['win']:
        current = 0
        for w in wins:
            streaks.append(current)
            if w == 1:
                current = current + 1 if current > 0 else 1
            else:
                current = current - 1 if current < 0 else -1
    log['streak'] = streaks
    form_cols.append('streak')
    log_print(f"✓ {len(form_cols)} form features per team")

    # ============================================================================
    # REST AND SCHEDULE
    # ============================================================================

    log_print("\n[STEP 5] Computing rest and schedule features...")
    prev_date = grouped['game_date'].shift(1)
    log['rest_days'] = (log['game_date'] - prev_date).dt.days.clip(upper=7).fillna(7)
    log['back_to_back'] = (log['rest_days'] == 1).astype(int)

    # Prior games in the 7 days before tip-off: position in the team's log minus
    # the position of its first game on or after (date - 7 days)
    def count_last7(dates):
        d = dates.values
        return pd.Series(np.arange(len(d)) - np.searchsorted(d, d - np.timedelta64(7, 'D')),
                         index=dates.index)
    log['games_last7'] = grouped['game_date'].transform(count_last7)
    schedule_cols = ['rest_days', 'back_to_back', 'games_last7']
    log_print("✓ rest_days, back_to_back, games_last7")

    # ============================================================================
    # SEASON-TO-DATE RECORDS (reset each season, shrunk toward .500)
    # ============================================================================

    log_print("\n[STEP 6] Computing season-to-date records...")
    season_groups = log.groupby(['team_id', 'season'], sort=False)
    games_before = season_groups.cumcount()
    wins_before = season_groups['win'].cumsum() - log['win']
    margin_before = season_groups['margin'].cumsum() - log['margin']

    log['season_games_played'] = games_before
    log['season_win_pct'] = (wins_before + 0.5 * SHRINK_GAMES) / (games_before + SHRINK_GAMES)
    log['season_avg_margin'] = (margin_before / games_before.replace(0, np.nan)).fillna(0)

    # Venue-specific record: home games for the home team, road games for the away team
    venue_groups = log.groupby(['team_id', 'season', 'is_home'], sort=False)
    venue_games = venue_groups.cumcount()
    venue_wins = venue_groups['win'].cumsum() - log['win']
    log['venue_win_pct'] = (venue_wins + 0.5 * SHRINK_GAMES) / (venue_games + SHRINK_GAMES)
    season_cols = ['season_games_played', 'season_win_pct', 'season_avg_margin', 'venue_win_pct']
    log_print("✓ season win%, avg margin, venue win%")

    # ============================================================================
    # BACK TO ONE ROW PER GAME
    # ============================================================================

    log_print("\n[STEP 7] Joining home and away features...")
    team_feats = form_cols + schedule_cols + season_cols
    home = log[log['is_home'] == 1][['game_id'] + team_feats].add_prefix('home_')
    away = log[log['is_home'] == 0][['game_id'] + team_feats].add_prefix('away_')
    df = (games[['game_id', 'game_date', 'season', 'team_id_home', 'team_id_away',
                 'team_abbreviation_home', 'team_abbreviation_away', 'is_playoffs',
                 'elo_home', 'elo_away', 'elo_diff', 'elo_home_win_prob', 'home_team_win']]
          .merge(home, left_on='game_id', right_on='home_game_id')
          .merge(away, left_on='game_id', right_on='away_game_id')
          .drop(columns=['home_game_id', 'away_game_id']))

    diffs = pd.DataFrame({f'diff_{f}': df[f'home_{f}'] - df[f'away_{f}'] for f in team_feats})
    df = pd.concat([df, diffs], axis=1)

    df = df[df['season'] >= MODEL_START_SEASON].reset_index(drop=True)

    # One-hot team identity, keyed on the stable team_id and named by current abbreviation
    current_abbr = (games.sort_values('game_date')
                    .groupby('team_id_home')['team_abbreviation_home'].last())
    for venue in ('home', 'away'):
        names = df[f'team_id_{venue}'].map(current_abbr)
        dummies = pd.get_dummies(names, prefix=f'{venue}_team', dtype=int)
        df = pd.concat([df, dummies], axis=1)
    df = df.copy()
    team_cols = [c for c in df.columns if c.startswith(('home_team_', 'away_team_'))
                 and c != 'home_team_win']
    log_print(f"✓ {len(df):,} games from {MODEL_START_SEASON}-{MODEL_START_SEASON + 1 - 2000:02d} on, "
              f"{len(team_cols)} team indicator columns")

    return df, team_feats, team_cols


def main():
    print("=" * 80)
    print("NBA PHASE 3 - PRE-GAME FEATURE REBUILD")
    print("=" * 80)

    print("\n[STEP 1] Loading raw games...")
    games = load_games()
    print(f"Regular season + playoff games (all history): {len(games):,}")

    df, team_feats, team_cols = build_features(games)

    # ============================================================================
    # SPLIT BY SEASON
    # ============================================================================

    print("\n[STEP 8] Splitting by season...")
    df['data_split'] = np.select(
        [df['season'].isin(TRAIN_SEASONS), df['season'].isin(VAL_SEASONS),
         df['season'].isin(TEST_SEASONS)],
        ['train', 'val', 'test'], default='unused')
    df = df[df['data_split'] != 'unused'].reset_index(drop=True)
    for split in ['train', 'val', 'test']:
        part = df[df['data_split'] == split]
        print(f"  {split:5s}: {len(part):,} games, seasons {part['season'].min()}-{part['season'].max()}, "
              f"home win rate {part['home_team_win'].mean():.3f}")

    # ============================================================================
    # CORRELATION FILTER (fit on train only)
    # ============================================================================

    print(f"\n[STEP 9] Correlation filter (|r| >= {CORR_THRESHOLD}, train only)...")
    elo_cols = ['elo_home', 'elo_away', 'elo_diff', 'elo_home_win_prob']
    diff_cols = [f'diff_{f}' for f in team_feats]
    side_cols = [f'{v}_{f}' for f in team_feats for v in ('home', 'away')]
    # Candidates in priority order: earlier columns win ties against later ones
    candidates = elo_cols + diff_cols + side_cols

    # Streaks bypass the filter (momentum is a deliberate modeling choice) and do
    # not knock out other features either
    protected = [c for c in candidates if c.endswith('_streak')]
    candidates = [c for c in candidates if c not in protected]

    corr = df.loc[df['data_split'] == 'train', candidates].corr().abs()
    kept, dropped = [], {}
    for col in candidates:
        clash = next((k for k in kept if corr.loc[col, k] >= CORR_THRESHOLD), None)
        if clash is None:
            kept.append(col)
        else:
            dropped[col] = {'correlated_with': clash, 'r': round(float(corr.loc[col, clash]), 3)}
    kept = protected + kept
    print(f"✓ kept {len(kept)} of {len(protected) + len(candidates)} continuous features "
          f"({len(protected)} streak features exempt), dropped {len(dropped)}")

    feature_cols = kept + ['is_playoffs'] + team_cols

    # ============================================================================
    # SAVE
    # ============================================================================

    print("\n[STEP 10] Saving datasets...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_cols = ['game_id', 'game_date', 'season', 'data_split',
                 'team_abbreviation_home', 'team_abbreviation_away']
    out = df[meta_cols + ['home_team_win'] + feature_cols]
    out.to_csv(OUT_DIR / 'nba_pregame_full.csv', index=False)
    for split in ['train', 'val', 'test']:
        out[out['data_split'] == split].to_csv(OUT_DIR / f'nba_pregame_{split}.csv', index=False)

    config = {
        'target': 'home_team_win',
        'features': feature_cols,
        'continuous_features': kept,
        'binary_features': ['is_playoffs'] + team_cols,
        'team_features': team_cols,
        'dropped_by_correlation': dropped,
        'meta_columns': meta_cols,
        'splits': {'train': list(TRAIN_SEASONS), 'val': list(VAL_SEASONS),
                   'test': list(TEST_SEASONS)},
        'elo': {'init': ELO_INIT, 'k': ELO_K, 'home_adv': ELO_HOME_ADV,
                'season_carry': ELO_CARRY, 'mean': ELO_MEAN},
        'ewm_spans': EWM_SPANS,
        'season_shrink_games': SHRINK_GAMES,
        'corr_threshold': CORR_THRESHOLD,
    }
    (OUT_DIR / 'nba_pregame_feature_config.json').write_text(json.dumps(config, indent=2))
    print(f"✓ {len(out):,} games, {len(feature_cols)} features "
          f"({len(kept)} continuous, {len(team_cols)} team, 1 playoff flag) -> {OUT_DIR}")


if __name__ == '__main__':
    main()
