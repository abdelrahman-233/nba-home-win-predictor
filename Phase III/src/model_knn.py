"""
NBA Basketball Game Outcome Prediction - k-Nearest Neighbors
Phase 3: Majority vote of the most similar past games in standardized feature space
"""

from sklearn.neighbors import KNeighborsClassifier

from common import run_experiment

if __name__ == '__main__':
    run_experiment(
        name='k-Nearest Neighbors',
        slug='knn',
        estimator=KNeighborsClassifier(),
        param_grid={
            'n_neighbors': [15, 50, 100, 200, 400, 800, 1600],
            'weights': ['uniform', 'distance'],
            'p': [1, 2],
        },
        notes='p=1 is Manhattan distance, p=2 Euclidean; large k smooths the decision '
              'boundary, which suits a noisy outcome.',
    )
