"""
Write the score-only game history (1946-47 to 2022-23) from the Kaggle game.csv
used in Phases II-IV to data/seed/history_games.csv, so Phase V runs without the
original dataset. Live seasons from 2023-24 on come from nba_api instead.
"""

from pathlib import Path

import pandas as pd

PHASE_DIR = Path(__file__).resolve().parents[2]
KAGGLE = PHASE_DIR.parent / 'data/basketball/csv/Using/game.csv'
OUT = PHASE_DIR / 'data/seed/history_games.csv'


def main():
    g = pd.read_csv(KAGGLE, usecols=['season_id', 'season_type', 'game_id', 'game_date',
                                     'team_id_home', 'team_id_away', 'team_abbreviation_home',
                                     'team_abbreviation_away', 'pts_home', 'pts_away'])
    g = g[g['season_type'].isin(['Regular Season', 'Playoffs'])]
    out = pd.DataFrame({
        'game_id': g['game_id'].astype(int).map(lambda x: f'{x:010d}'),
        'game_date': pd.to_datetime(g['game_date']).dt.strftime('%Y-%m-%d'),
        'season': g['season_id'].astype(str).str[-4:].astype(int),
        'is_playoffs': (g['season_type'] == 'Playoffs').astype(int),
        'home_id': g['team_id_home'].astype(int),
        'away_id': g['team_id_away'].astype(int),
        'home_abbr': g['team_abbreviation_home'],
        'away_abbr': g['team_abbreviation_away'],
        'home_pts': g['pts_home'].astype(int),
        'away_pts': g['pts_away'].astype(int),
    }).sort_values(['game_date', 'game_id'])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f'{len(out):,} games, seasons {out.season.min()}-{out.season.max()} -> {OUT}')


if __name__ == '__main__':
    main()
