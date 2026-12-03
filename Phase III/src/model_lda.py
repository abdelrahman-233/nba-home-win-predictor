"""
NBA Basketball Game Outcome Prediction - Linear Discriminant Analysis
Phase 3: Shared-covariance Gaussian classes; covariance shrinkage tuned
"""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from common import run_experiment

if __name__ == '__main__':
    run_experiment(
        name='Linear Discriminant Analysis',
        slug='lda',
        estimator=LinearDiscriminantAnalysis(solver='lsqr'),
        param_grid={
            'shrinkage': [None, 'auto', 0.01, 0.05, 0.1, 0.3, 0.5, 0.8],
        },
        notes="shrinkage blends the empirical covariance with a scaled identity; "
              "'auto' uses the Ledoit-Wolf estimate.",
    )
