"""
NBA Basketball Game Outcome Prediction - Gaussian Naive Bayes
Phase 3: Class-conditional Gaussians with a feature-independence assumption
"""

import numpy as np
from sklearn.naive_bayes import GaussianNB

from common import run_experiment

if __name__ == '__main__':
    run_experiment(
        name='Gaussian Naive Bayes',
        slug='naive_bayes',
        estimator=GaussianNB(),
        param_grid={
            'var_smoothing': np.logspace(-11, -1, 11).tolist(),
        },
        notes='var_smoothing adds a fraction of the largest feature variance to every '
              'variance; larger values smooth the class-conditional densities.',
    )
