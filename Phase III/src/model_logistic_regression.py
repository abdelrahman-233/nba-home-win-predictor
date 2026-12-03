"""
NBA Basketball Game Outcome Prediction - Logistic Regression
Phase 3: Linear model of the log-odds of a home win; L1/L2 regularization tuned
"""

from sklearn.linear_model import LogisticRegression

from common import SEED, run_experiment

if __name__ == '__main__':
    run_experiment(
        name='Logistic Regression',
        slug='logistic_regression',
        estimator=LogisticRegression(solver='liblinear', max_iter=5000, random_state=SEED),
        param_grid={
            'C': [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0],
            'penalty': ['l1', 'l2'],
        },
        notes='C is inverse regularization strength; l1 also performs feature selection.',
    )
