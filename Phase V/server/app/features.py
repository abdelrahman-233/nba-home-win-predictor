"""
Shared score-only feature engine (training and serving use this one module).

The 14 features of the Phase 4 design are computed from schedules and final
scores alone. Games are processed in date order; each game's features come only
from games strictly before it, so nothing from a game's own result reaches its
features. Completed games then update the team states; upcoming games (status
'scheduled' or 'live') only count towards the schedule features (rest days,
back-to-backs, games in the last 7 days) of later games, since their results
are unknown.

It reproduces the definitions in Phase III/src/build_features.py (checked by
tests/test_feature_parity.py) with a single pass that also works for games
that have not been played yet.
"""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

FEATURES = [
    'elo_diff', 'elo_home', 'elo_away',
    'diff_ewm5_win', 'diff_last10_wins', 'diff_streak', 'diff_ewm5_margin',
    'diff_season_avg_margin', 'diff_venue_win_pct',
    'diff_rest_days', 'home_back_to_back', 'away_back_to_back', 'diff_games_last7',
    'is_playoffs',
]

# Elo (FiveThirtyEight NBA model), as in Phase III
ELO_INIT = 1500
ELO_K = 20
ELO_HOME_ADV = 100
ELO_CARRY = 0.75
ELO_MEAN = 1505

EWM_ALPHA = 2 / (5 + 1)     # span 5
SHRINK_GAMES = 5            # venue record prior: 5 games at .500
MAX_REST = 7

FINAL = 'final'


@dataclass
class TeamState:
    elo: float = ELO_INIT
    last_season: int | None = None
    # adjusted EWMA (pandas adjust=True): numerator and denominator
    win_num: float = 0.0
    win_den: float = 0.0
    margin_num: float = 0.0
    margin_den: float = 0.0
    last10: deque = field(default_factory=lambda: deque(maxlen=10))
    streak: int = 0
    dates: list = field(default_factory=list)          # every game processed (incl. upcoming)
    last_final_date: object = None
    season_games: dict = field(default_factory=dict)   # season -> games played
    season_margin: dict = field(default_factory=dict)  # season -> margin sum
    season_wins: dict = field(default_factory=dict)    # season -> wins
    venue_games: dict = field(default_factory=dict)    # (season, is_home) -> games
    venue_wins: dict = field(default_factory=dict)     # (season, is_home) -> wins

    def ewm_win(self):
        return self.win_num / self.win_den if self.win_den else np.nan

    def ewm_margin(self):
        return self.margin_num / self.margin_den if self.margin_den else np.nan

    def last10_wins(self):
        return float(sum(self.last10)) if self.last10 else np.nan

    def season_avg_margin(self, season):
        n = self.season_games.get(season, 0)
        return self.season_margin.get(season, 0.0) / n if n else 0.0

    def venue_win_pct(self, season, is_home):
        key = (season, is_home)
        return ((self.venue_wins.get(key, 0) + 0.5 * SHRINK_GAMES)
                / (self.venue_games.get(key, 0) + SHRINK_GAMES))

    def schedule(self, day):
        """Rest days, back-to-back flag and games in the 7 days before `day`."""
        if self.dates:
            rest = min((day - self.dates[-1]).days, MAX_REST)
        else:
            rest = MAX_REST
        last7 = len(self.dates) - bisect_left(self.dates, day - timedelta(days=7))
        return rest, int(rest == 1), last7


def expected_home(elo_home, elo_away):
    return 1 / (1 + 10 ** (-(elo_home + ELO_HOME_ADV - elo_away) / 400))


def mov_multiplier(margin, elo_diff_winner):
    return ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)


def _prepare(games: pd.DataFrame) -> pd.DataFrame:
    df = games.copy()
    df['game_date'] = pd.to_datetime(df['game_date']).dt.normalize()
    df['game_id'] = df['game_id'].astype(str)
    return df.sort_values(['game_date', 'game_id'], kind='mergesort').reset_index(drop=True)


def compute_features(games: pd.DataFrame, return_states: bool = False):
    """
    games: one row per game with game_id, game_date, season, is_playoffs,
    home_id, away_id, home_pts, away_pts, status ('final', 'scheduled', 'live').

    Returns a DataFrame indexed like the date-sorted input with game_id, the
    14 FEATURES, elo_home_win_prob and the raw per-team values used for
    explanations. With return_states=True also returns {team_id: TeamState}.
    """
    df = _prepare(games)
    states: dict[int, TeamState] = {}
    rows = []

    for g in df.itertuples(index=False):
        day = g.game_date.date()
        season = int(g.season)
        h, a = int(g.home_id), int(g.away_id)
        for t in (h, a):
            st = states.get(t)
            if st is None:
                st = states[t] = TeamState()
            elif st.last_season != season:
                st.elo = ELO_CARRY * st.elo + (1 - ELO_CARRY) * ELO_MEAN
            st.last_season = season
        sh, sa = states[h], states[a]

        rest_h, b2b_h, last7_h = sh.schedule(day)
        rest_a, b2b_a, last7_a = sa.schedule(day)
        p_elo = expected_home(sh.elo, sa.elo)
        row = {
            'game_id': g.game_id,
            'elo_home': sh.elo, 'elo_away': sa.elo, 'elo_diff': sh.elo - sa.elo,
            'elo_home_win_prob': p_elo,
            'home_ewm5_win': sh.ewm_win(), 'away_ewm5_win': sa.ewm_win(),
            'home_last10_wins': sh.last10_wins(), 'away_last10_wins': sa.last10_wins(),
            'home_streak': sh.streak, 'away_streak': sa.streak,
            'home_ewm5_margin': sh.ewm_margin(), 'away_ewm5_margin': sa.ewm_margin(),
            'home_season_avg_margin': sh.season_avg_margin(season),
            'away_season_avg_margin': sa.season_avg_margin(season),
            'home_venue_win_pct': sh.venue_win_pct(season, 1),
            'away_venue_win_pct': sa.venue_win_pct(season, 0),
            'home_rest_days': rest_h, 'away_rest_days': rest_a,
            'home_back_to_back': b2b_h, 'away_back_to_back': b2b_a,
            'home_games_last7': last7_h, 'away_games_last7': last7_a,
            'is_playoffs': int(g.is_playoffs),
        }
        for f in ('ewm5_win', 'last10_wins', 'streak', 'ewm5_margin', 'season_avg_margin',
                  'venue_win_pct', 'rest_days', 'games_last7'):
            row[f'diff_{f}'] = row[f'home_{f}'] - row[f'away_{f}']
        rows.append(row)

        sh.dates.append(day)
        sa.dates.append(day)
        if g.status != FINAL:
            continue

        # ---- update states with the result -----------------------------------
        margin = float(g.home_pts) - float(g.away_pts)
        home_won = int(margin > 0)
        winner_diff = (sh.elo + ELO_HOME_ADV - sa.elo) if home_won else (sa.elo - sh.elo - ELO_HOME_ADV)
        shift = ELO_K * mov_multiplier(margin, winner_diff) * (home_won - p_elo)
        sh.elo += shift
        sa.elo -= shift

        for st, won, m, is_home in ((sh, home_won, margin, 1), (sa, 1 - home_won, -margin, 0)):
            st.win_num = st.win_num * (1 - EWM_ALPHA) + won
            st.win_den = st.win_den * (1 - EWM_ALPHA) + 1
            st.margin_num = st.margin_num * (1 - EWM_ALPHA) + m
            st.margin_den = st.margin_den * (1 - EWM_ALPHA) + 1
            st.last10.append(won)
            if won:
                st.streak = st.streak + 1 if st.streak > 0 else 1
            else:
                st.streak = st.streak - 1 if st.streak < 0 else -1
            st.season_games[season] = st.season_games.get(season, 0) + 1
            st.season_margin[season] = st.season_margin.get(season, 0.0) + m
            st.season_wins[season] = st.season_wins.get(season, 0) + won
            key = (season, is_home)
            st.venue_games[key] = st.venue_games.get(key, 0) + 1
            st.venue_wins[key] = st.venue_wins.get(key, 0) + won
            st.last_final_date = day

    out = pd.DataFrame(rows)
    out.index = df.index
    if return_states:
        return out, states
    return out


def team_snapshot(st: TeamState, season: int) -> dict:
    """Current state of one team, for the team_state table and the client."""
    played = st.season_games.get(season, 0)
    wins = st.season_wins.get(season, 0)
    return {
        'elo': round(st.elo, 1),
        'ewm5_win': None if np.isnan(st.ewm_win()) else round(st.ewm_win(), 3),
        'ewm5_margin': None if np.isnan(st.ewm_margin()) else round(st.ewm_margin(), 2),
        'last10_wins': None if np.isnan(st.last10_wins()) else int(st.last10_wins()),
        'streak': st.streak,
        'last_game_date': st.last_final_date.isoformat() if st.last_final_date else None,
        'season_wins': wins,
        'season_losses': played - wins,
        'season_avg_margin': round(st.season_avg_margin(season), 2),
        'home_win_pct': round(st.venue_win_pct(season, 1), 3),
        'road_win_pct': round(st.venue_win_pct(season, 0), 3),
    }
