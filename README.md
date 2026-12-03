# NBA Home-Win Predictor

A machine-learning system that predicts the probability that the home team wins an NBA game, using only information available before tip-off. It was built in five phases, from data preparation to a deployed web service. The service explains every prediction, learns from user-reported results, and retrains itself safely.

![Game page](Phase%20V/report/figures/detail.png)

## Highlights

- **Model:** L1-regularised logistic regression on 14 features built from past game scores and dates: FiveThirtyEight-style margin-of-victory Elo, recent form and point margin, home/road records, rest and back-to-backs.
- **Validation:** C is tuned by 5-fold time-series cross-validation (ROC-AUC). Recent seasons are weighted more (0.8 per season) to handle drift.
- **Results:**
  - 2025-26 season (held out): **69.1% accuracy, ROC-AUC 0.734**, against 67.3% for an Elo-only baseline.
  - Cross-validation: ROC-AUC 0.709 ± 0.021.
- **App:**
  - FastAPI service and web client: probabilities, a confidence label, and per-feature reasons for each game.
  - Live data from NBA.com (`nba_api`), with automatic fallback to the balldontlie API.
- **Online learning:**
  - User-reported results become training labels.
  - Retraining runs on a schedule or on demand.
  - A new model goes live only if its holdout log loss is no worse than the current model's.

## Repository layout

| Folder | Phase | Contents |
|---|---|---|
| `Phase II/` | Data preparation | ACM report (PDF) and preprocessing / feature-engineering scripts |
| `Phase III/` | Model comparison | Leakage-free feature pipeline, ten models compared, statistical tests, streak ablation; report, figures and result tables |
| `Phase IV/` | System design | Score-only feature experiment (14 vs 70 features), recency weighting, service design; report |
| `Phase V/` | Implementation | FastAPI server, web client, tests, Docker, final report. See [`Phase V/README.md`](Phase%20V/README.md) |

## Run the app

```bash
cd "Phase V"
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements-dev.txt
cp .env.example .env            # set ADMIN_TOKEN (and BALLDONTLIE_API_KEY, optional)
cd server && ../.venv/bin/python -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000 (API docs at `/docs`). Or with Docker: `cd "Phase V" && docker compose up --build`.

Tests: `cd "Phase V" && .venv/bin/python -m pytest tests -q`

## Data

- **Historical games:** the [Kaggle NBA Database](https://www.kaggle.com/datasets/wyattowalsh/basketball) by Wyatt Walsh.
  - The raw dataset (about 5 GB) is not included.
  - Phase V ships a 4 MB score-only extract (`Phase V/data/seed/history_games.csv`, 1946-47 to 2022-23).
- **Live seasons (2023-24 on):** fetched at run time from NBA.com via `nba_api`, or from balldontlie.

## Tech

Python, scikit-learn, pandas, NumPy, FastAPI, SQLite, Docker, vanilla JavaScript, pytest, LaTeX (ACM format).

## Author

Abdelrahman Eid. University machine-learning course project, 2026.
