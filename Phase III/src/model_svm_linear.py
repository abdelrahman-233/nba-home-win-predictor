"""
NBA Basketball Game Outcome Prediction - Linear Support Vector Machine
Phase 3: Maximum-margin linear classifier; Platt-calibrated for probabilities
"""

from sklearn.svm import LinearSVC

from common import SEED, run_experiment

if __name__ == '__main__':
    run_experiment(
        name='Linear SVM',
        slug='svm_linear',
        estimator=LinearSVC(dual=False, max_iter=10000, random_state=SEED),
        param_grid={
            'C': [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0],
        },
        calibrate=True,
        notes='Hinge loss with L2 penalty. SVMs output margins, so final fits are wrapped '
              'in sigmoid calibration (fit on time-ordered folds of the training data).',
    )
