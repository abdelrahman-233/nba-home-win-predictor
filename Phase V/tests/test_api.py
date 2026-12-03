"""API contract tests, run against the fake data source."""

import math

from app import config, db, training


def _today_games(client):
    r = client.get('/api/v1/games')
    assert r.status_code == 200
    return r.json()


def test_health(client):
    r = client.get('/api/v1/health')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok' and body['games_stored'] > 10000
    # the provisional seed-only model (v1) was replaced after the back-fill (v2)
    assert body['model_version'] == 2


def test_games_today_have_predictions(client):
    body = _today_games(client)
    assert len(body['games']) == 6
    for g in body['games']:
        p = g['prediction']
        assert 0 < p['home_win_probability'] < 1
        assert p['confidence'] in ('Toss-up', 'Lean', 'Strong favourite')
        assert p['predicted_winner'] in (g['home']['abbr'], g['away']['abbr'])
    assert body['data']['data_as_of'] is not None


def test_games_date_limits(client):
    assert client.get('/api/v1/games', params={'date': '2099-01-01'}).status_code == 400
    assert client.get('/api/v1/games', params={'date': 'not-a-date'}).status_code == 422


def test_prediction_detail_is_consistent(client):
    gid = _today_games(client)['games'][1]['game_id']
    r = client.get(f'/api/v1/games/{gid}/prediction')
    assert r.status_code == 200
    body = r.json()
    pred = body['prediction']
    # the reasons add up to the prediction: logit = intercept + sum of contributions
    card = client.get('/api/v1/model').json()
    intercept = card['active']['coefficients']['intercept']
    logit = intercept + sum(x['effect'] for x in pred['reasons'])
    assert abs(1 / (1 + math.exp(-logit)) - pred['home_win_probability']) < 2e-3
    effects = [abs(x['effect']) for x in pred['reasons']]
    assert effects == sorted(effects, reverse=True)
    assert len(pred['top_reasons']) == 3 and all(x['text'] for x in pred['reasons'])


def test_unknown_game(client):
    assert client.get('/api/v1/games/0029999999/prediction').status_code == 404
    assert client.post('/api/v1/games/0029999999/result', json={'winner': 'home'}).status_code == 404


def test_feedback_rules(client):
    games = _today_games(client)['games']
    started = next(g for g in games if g['can_report_result'])
    upcoming = next(g for g in games if not g['can_report_result'])

    r = client.post(f"/api/v1/games/{upcoming['game_id']}/result", json={'winner': 'home'})
    assert r.status_code == 409                       # before tip-off
    assert client.post(f"/api/v1/games/{started['game_id']}/result",
                       json={'winner': 'nobody'}).status_code == 422

    first = client.post(f"/api/v1/games/{started['game_id']}/result", json={'winner': 'away'}).json()
    assert first['used_as_label'] is True and first['label'] == 'away'
    second = client.post(f"/api/v1/games/{started['game_id']}/result", json={'winner': 'home'}).json()
    assert second['used_as_label'] is False and second['label'] == 'away'   # first report wins

    # the reported game (no official result yet) is now a training sample with that label
    with db.session() as conn:
        df = training.training_frame(conn)
    row = df[df['game_id'] == started['game_id']]
    assert len(row) == 1 and row.iloc[0]['home_team_win'] == 0 and row.iloc[0]['label_source'] == 'feedback'


def test_feedback_only_current_season(client):
    with db.session() as conn:
        old = conn.execute('SELECT game_id FROM games WHERE season = 2022 LIMIT 1').fetchone()[0]
    assert client.post(f'/api/v1/games/{old}/result', json={'winner': 'home'}).status_code == 409


def test_admin_retrain_needs_token(client):
    assert client.post('/api/v1/admin/retrain').status_code == 401
    assert client.post('/api/v1/admin/retrain', headers={'X-Admin-Token': 'wrong'}).status_code == 401


def test_admin_retrain_runs_promotion_check(client):
    r = client.post('/api/v1/admin/retrain', headers={'X-Admin-Token': 'test-token'})
    assert r.status_code == 200
    body = r.json()
    promo = body['promotion']
    assert promo['holdout_games'] >= 30
    assert set(promo['challenger']) >= {'log_loss', 'accuracy'}
    expected = promo['challenger']['log_loss'] <= promo['champion']['log_loss'] + config.PROMOTION_TOLERANCE
    assert body['promoted'] == expected
    card = client.get('/api/v1/model').json()
    assert card['history'][0]['version'] == body['version']
    assert card['history'][0]['status'] == ('active' if body['promoted'] else 'rejected')
    assert card['active']['version'] == body['active_version']


def test_stale_data_is_served_when_sources_fail(client, fake_source):
    fake_source.fail = True
    from app import refresh
    out = refresh.maybe_refresh(force=True)
    assert out['reason'] == 'failed'
    body = _today_games(client)
    assert body['data']['stale'] is True and len(body['games']) == 6
    fake_source.fail = False
    assert refresh.maybe_refresh(force=True)['refreshed'] is True
    assert client.get('/api/v1/health').json()['data']['stale'] is False


def test_client_is_served(client):
    r = client.get('/')
    assert r.status_code == 200 and '<html' in r.text.lower()
