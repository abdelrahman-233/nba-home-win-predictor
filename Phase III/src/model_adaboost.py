"""
NBA Basketball Game Outcome Prediction - AdaBoost
Phase 3: Sequentially reweighted shallow trees
"""

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from common import SEED, run_experiment

if __name__ == '__main__':
    run_experiment(
        name='AdaBoost',
        slug='adaboost',
        estimator=AdaBoostClassifier(random_state=SEED),
        param_grid={
            'estimator': [DecisionTreeClassifier(max_depth=1), DecisionTreeClassifier(max_depth=2)],
            'n_estimators': [100, 300, 600],
            'learning_rate': [0.01, 0.05, 0.1, 0.5, 1.0],
        },
        scale=False,
        notes='Base learners are decision stumps (depth 1) or depth-2 trees.',
    )
