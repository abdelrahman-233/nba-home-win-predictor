"""
FastAPI model service. Run from Phase V/server:

    uvicorn app.main:app --port 8000

REST API under /api/v1; the web client is served at /.
"""

import logging
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, service, store, training

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
log = logging.getLogger('nba.api')

MAX_DAYS_AHEAD = 7


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.bootstrap()
    scheduler = None
    if config.START_SCHEDULER:
        scheduler = training.Scheduler()
        scheduler.start()
    yield
    if scheduler:
        scheduler.stop()


app = FastAPI(title='NBA Home-Win Predictor', version='1.0',
              description='Pre-game home-win probabilities for NBA games, with reasons, '
                          'user-reported results and periodic retraining.',
              lifespan=lifespan)


class ResultReport(BaseModel):
    winner: Literal['home', 'away']


def _require_admin(token):
    if not config.ADMIN_TOKEN:
        raise HTTPException(503, 'Admin actions are disabled: set ADMIN_TOKEN in .env')
    if token != config.ADMIN_TOKEN:
        raise HTTPException(401, 'Missing or wrong admin token')


@app.get('/api/v1/games')
def list_games(date_: date | None = Query(None, alias='date', description='YYYY-MM-DD, default today (US Eastern)')):
    """Games on one date, each with a prediction summary."""
    today = store.today_et()
    day = date_ or today
    if day > today + timedelta(days=MAX_DAYS_AHEAD):
        raise HTTPException(400, f'predictions are available up to {MAX_DAYS_AHEAD} days ahead')
    return service.games_on(day)


@app.get('/api/v1/games/{game_id}/prediction')
def game_prediction(game_id: str):
    """Full prediction for one game: probability, confidence label and reasons."""
    try:
        return service.game_detail(game_id)
    except service.NotFound:
        raise HTTPException(404, f'unknown game {game_id}')


@app.post('/api/v1/games/{game_id}/result')
def report_result(game_id: str, report: ResultReport):
    """User feedback: who actually won. The first report becomes a training sample."""
    try:
        return service.report_result(game_id, report.winner)
    except service.NotFound:
        raise HTTPException(404, f'unknown game {game_id}')
    except service.BadRequest as exc:
        raise HTTPException(409, str(exc))


@app.get('/api/v1/model')
def model_card():
    """Active model card, feedback counts, retraining schedule and model history."""
    return service.model_card()


@app.get('/api/v1/health')
def health():
    return service.health()


@app.post('/api/v1/admin/retrain')
def retrain_now(x_admin_token: str | None = Header(None)):
    """Run the retraining job now (same job as the scheduled one). Needs X-Admin-Token."""
    _require_admin(x_admin_token)
    try:
        return training.retrain(trigger='manual')
    except training.RetrainBusy as exc:
        raise HTTPException(409, str(exc))


# ---- web client ------------------------------------------------------------------

@app.middleware('http')
async def revalidate_client_files(request, call_next):
    """Browsers must re-check the client files, so a new version is never hidden by a cache."""
    response = await call_next(request)
    if not request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-cache'
    return response


if config.CLIENT_DIR.exists():
    app.mount('/static', StaticFiles(directory=config.CLIENT_DIR), name='static')

    @app.get('/', include_in_schema=False)
    def index():
        return FileResponse(config.CLIENT_DIR / 'index.html')
