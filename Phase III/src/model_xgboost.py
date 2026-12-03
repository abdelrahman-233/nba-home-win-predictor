"""
NBA Basketball Game Outcome Prediction - Gradient Boosting (XGBoost)
Phase 3: Regularized gradient-boosted trees; randomized hyperparameter search
"""

from xgboost import XGBClassifier

from common import SEED, run_experiment

if __name__ == '__main__':
    run_experiment(
        name='Gradient Boosting (XGBoost)',
        slug='xgboost',
        estimator=XGBClassifier(tree_method='hist', eval_metric='logloss',
                                n_jobs=1, random_state=SEED),
        param_grid={
            'n_estimators': [200, 400, 800],
            'max_depth': [2, 3, 4, 6],
            'learning_rate': [0.01, 0.03, 0.1],
            'subsample': [0.7, 0.85, 1.0],
            'colsample_bytree': [0.5, 0.7, 1.0],
            'min_child_weight': [1, 5, 20],
            'reg_lambda': [1, 5, 10],
        },
        scale=False,
        n_iter=40,
        notes='40 random configurations; subsample/colsample add stochasticity, '
              'reg_lambda is L2 on leaf weights.',
    )
