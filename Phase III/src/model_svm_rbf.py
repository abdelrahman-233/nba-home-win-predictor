"""
NBA Basketball Game Outcome Prediction - RBF-Kernel Support Vector Machine
Phase 3: Non-linear maximum-margin classifier; Platt-calibrated for probabilities
"""

from sklearn.svm import SVC

from common import SEED, run_experiment

if __name__ == '__main__':
    run_experiment(
        name='RBF SVM',
        slug='svm_rbf',
        estimator=SVC(kernel='rbf', cache_size=1000, random_state=SEED),
        param_grid={
            'C': [0.1, 1.0, 10.0],
            'gamma': ['scale', 0.001, 0.003],
        },
        calibrate=True,
        notes="gamma sets the kernel width ('scale' = 1 / (n_features * X.var())); "
              "C trades margin width against training errors.",
    )
