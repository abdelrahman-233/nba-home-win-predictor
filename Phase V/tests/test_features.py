"""Unit tests of the feature engine: definitions and the no-leakage property."""

import numpy as np
import pandas as pd

from app.features import ELO_HOME_ADV, ELO_INIT, FEATURES, compute_features, expected_home

A, B, C = 1, 2, 3


def games(rows):
    return pd.DataFrame([{'game_id': f'002000{i:04d}', 'game_date': d, 'season': 2026, 'is_playoffs': 0,
                          'home_id': h, 'away_id': a, 'home_pts': hp, 'away_pts': ap, 'status': st}
                         for i, (d, h, a, hp, ap, st) in enumerate(rows)])


TOY = games([
    ('2026-10-22', A, B, 110, 100, 'final'),
    ('2026-10-23', B, C, 99, 101, 'final'),
    ('2026-10-24', A, C, 120, 90, 'final'),
    ('2026-10-25', C, A, None, None, 'scheduled'),
    ('2026-10-28', B, A, None, None, 'scheduled'),
])


def test_first_game_uses_initial_ratings():
    f = compute_features(TOY).iloc[0]
    assert f['elo_home'] == ELO_INIT and f['elo_away'] == ELO_INIT
    assert np.isnan(f['diff_ewm5_win'])
    assert f['home_rest_days'] == 7 and f['diff_streak'] == 0


def test_elo_update_after_a_win():
    f = compute_features(TOY)
    p = expected_home(ELO_INIT, ELO_INIT)
    assert 0.5 < p < 1 and abs(p - 1 / (1 + 10 ** (-ELO_HOME_ADV / 400))) < 1e-12
    # A beat B at home, so A rises and B falls by the same amount
    a_after = f.iloc[2]['elo_home']
    b_after = f.iloc[1]['elo_home']
    assert a_after > ELO_INIT > b_after
    assert abs((a_after - ELO_INIT) - (ELO_INIT - b_after)) < 1e-9


def test_schedule_features():
    f = compute_features(TOY)
    # game 3 (A vs C on 10-24): A last played 10-22, C on 10-23 (back-to-back)
    g = f.iloc[2]
    assert g['home_rest_days'] == 2 and g['away_rest_days'] == 1
    assert g['away_back_to_back'] == 1 and g['home_back_to_back'] == 0
    # the scheduled game on 10-25 counts for the rest days of A's next game (10-28)
    assert f.iloc[4]['away_rest_days'] == 3
    assert f.iloc[4]['away_games_last7'] == 3


def test_streak_and_venue_record():
    f = compute_features(TOY)
    g = f.iloc[3]                       # C (home) vs A, after A won twice and C won then lost
    assert g['home_streak'] == -1 and g['away_streak'] == 2
    # C has only played away, so its home record is the prior (50%)
    assert g['home_venue_win_pct'] == 0.5
    assert abs(g['away_venue_win_pct'] - 0.5) < 1e-12   # A has not played on the road yet


def test_no_leakage_from_the_game_itself_or_later_games():
    base = compute_features(TOY)
    flipped = TOY.copy()
    flipped.loc[2, ['home_pts', 'away_pts']] = [80, 130]   # change game 3's result
    after = compute_features(flipped)
    # features of games up to and including game 3 are unchanged
    pd.testing.assert_frame_equal(base.iloc[:3][FEATURES], after.iloc[:3][FEATURES])
    # later games do see the changed result
    assert not np.allclose(base.iloc[3][FEATURES].astype(float), after.iloc[3][FEATURES].astype(float))


def test_upcoming_games_do_not_update_form():
    f = compute_features(TOY)
    # the 10-28 game sees A's form after its two finals only (scheduled game ignored)
    assert f.iloc[4]['away_last10_wins'] == 2
