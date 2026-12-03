"""
NBA Basketball Game Outcome Prediction - Random Forest
Phase 3: Bagged decorrelated trees; randomized hyperparameter search
"""

from sklearn.ensemble import RandomForestClassifier

from common import SEED, run_experiment

if __name__ == '__main__':
    run_experiment(
        name='Random Forest',
        slug='random_forest',
        estimator=RandomForestClassifier(n_jobs=1, random_state=SEED),
        param_grid={
            'n_estimators': [300, 600],
            'max_depth': [6, 10, 15, None],
            'min_samples_leaf': [1, 5, 20, 50],
            'max_features': ['sqrt', 0.2, 0.4],
        },
        scale=False,
        n_iter=30,
        notes='30 random configurations from a 96-point grid (x2 for team one-hots).',
    )
