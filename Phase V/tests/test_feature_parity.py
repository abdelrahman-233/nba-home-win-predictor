"""
Parity test: the serving feature engine must reproduce the Phase III/IV training
features exactly. Runs Phase III's build_features on the Kaggle data (slow,
about a minute) and compares all 14 features for every game from 2010-11 on.
Skipped when the Phase III code or the Kaggle file is not present (e.g. Docker).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.features import FEATURES, compute_features

ROOT = Path(__file__).resolve().parents[2]
PHASE3_SRC = ROOT / 'Phase III' / 'src'
SEED = Path(__file__).resolve().parents[1] / 'data' / 'seed' / 'history_games.csv'

pytestmark = pytest.mark.skipif(
    not (PHASE3_SRC / 'build_features.py').exists() or not SEED.exists(),
    reason='Phase III code or seed data not available')


def test_engine_matches_phase3_features():
    sys.path.insert(0, str(PHASE3_SRC))
    import build_features as bf

    ref, _, _ = bf.build_features(bf.load_games(), verbose=False)
    ref['game_id'] = ref['game_id'].astype(int).map(lambda x: f'{x:010d}')

    seed = pd.read_csv(SEED, dtype={'game_id': str})
    seed['status'] = 'final'
    ours = compute_features(seed)

    merged = ref[['game_id'] + FEATURES].merge(ours[['game_id'] + FEATURES], on='game_id',
                                               suffixes=('_ref', '_new'))
    assert len(merged) == len(ref)
    for f in FEATURES:
        a, b = merged[f'{f}_ref'].astype(float), merged[f'{f}_new'].astype(float)
        assert np.allclose(a, b, atol=1e-9, equal_nan=True), (
            f, float((a - b).abs().max()))
