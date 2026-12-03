"""
NBA Basketball Game Outcome Prediction - Decision Tree
Phase 3: Single CART tree; depth and leaf size tuned to control overfitting
"""

from sklearn.tree import DecisionTreeClassifier

from common import SEED, run_experiment

if __name__ == '__main__':
    run_experiment(
        name='Decision Tree',
        slug='decision_tree',
        estimator=DecisionTreeClassifier(random_state=SEED),
        param_grid={
            'max_depth': [2, 3, 4, 5, 6, 8, 12, None],
            'min_samples_leaf': [1, 20, 50, 100, 200],
            'criterion': ['gini', 'entropy'],
        },
        scale=False,
        notes='Trees are scale-invariant, so features are not standardized.',
    )
