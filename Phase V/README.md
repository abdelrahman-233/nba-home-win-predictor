# NBA Home-Win Predictor (Phase V)

A model service (FastAPI) and a web client for pre-game home-win probabilities
of NBA games. It uses the final Phase 4 model: L1 logistic regression on 14
score-only features, with recency weights of 0.8 per season. Users can report
who won a game; those reports become training labels, and the model is
retrained on a fixed interval.

## Layout

```
server/app/
  config.py     settings from environment / .env
  features.py   shared score-only feature engine (training and serving)
  model.py      training recipe, registry, predictions and explanations
  db.py         SQLite schema and helpers
  sources.py    nba_api (primary) and balldontlie (backup) adapters
  refresh.py    back-fill and on-demand refresh (15-minute window, lock, stale fallback)
  training.py   training set, retraining job, promotion check, scheduler
  service.py    start-up and the logic behind each endpoint
  main.py       FastAPI app: REST API under /api/v1, web client at /
server/scripts/
  make_seed.py  writes data/seed/history_games.csv from the Kaggle data (1946-2023)
  bootstrap.py  builds the database and initial model without starting the server
client/         plain HTML/CSS/JS web client
tests/          pytest suite (feature parity with Phase III, leakage, API contract)
```

## Run locally

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements-dev.txt
cp .env.example .env        # then set ADMIN_TOKEN (and BALLDONTLIE_API_KEY if you have one)
cd server && ../.venv/bin/python -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000. The first start loads the history from the seed,
trains a provisional model and back-fills 2023-24 to today in the background.
Seasons come from NBA.com; if NBA.com fails, the rest come from balldontlie
(needs `BALLDONTLIE_API_KEY`; about 3 minutes a season at the free 5
requests/minute). Once the back-fill succeeds, the provisional model is
replaced automatically.

## Run with Docker

```bash
docker compose up --build
```

The SQLite database and the model files live in the `nba-data` volume.

## API (`/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/games?date=YYYY-MM-DD` | Games on a date (default today, US Eastern; up to 7 days ahead), each with probability, pick and confidence label |
| GET | `/games/{game_id}/prediction` | Full prediction: probability, confidence, reasons (per-feature contributions), team states |
| POST | `/games/{game_id}/result` | User feedback `{"winner": "home" \| "away"}`, allowed after tip-off for current-season games; the first report is the training label |
| GET | `/model` | Model card: weights, metrics, feedback counts, retraining schedule, model history |
| GET | `/health` | Service status and data freshness |
| POST | `/admin/retrain` | Run the retraining job now (header `X-Admin-Token`) |

Interactive documentation: http://localhost:8000/docs

## Online learning

- **Labels:** a game's label is the first user report if there is one,
  otherwise the official final score.
- **Schedule:** retraining runs every `RETRAIN_INTERVAL` (default `365d`; for
  a demo, for example `10m`). "Retrain now" on the Admin page runs the same job.
- **Each run:**
  1. Refreshes the data.
  2. Tunes C by expanding-window CV.
  3. Fits a challenger on the games before the holdout. The holdout is the
     labelled games newer than the active model's training data.
  4. Promotes the challenger, refitted on all labelled games, only if its
     holdout log loss is no worse than the active model's (within
     `PROMOTION_TOLERANCE`).
  5. Otherwise records the challenger as rejected.

## Tests

```bash
.venv/bin/python -m pytest tests -q
```
