"""Non-linear models: XGBoost, the main model of the thesis (TR Sections 3.4, 4.1, Appendix A7).

Step 7 of 10.
    Before      linear_models.py set the linear reference.
    Question    does XGBoost, which finds interactions and non-linear shapes on its own, beat it?
    Outcome     (scored in evaluation.py) no: 0.693 AUC and R2 0.278 on the 64 variables, against
                0.699 and 0.293 for the linear model; tuning does not change this (Appendix A7).
    Next        validation.py: are these scores tied to the country folds used?

XGBoost (gradient-boosted trees) was chosen because the predictors are many yes/no and categorical
answers, and trees handle them, their missing values and their interactions without manual specification.
Fixed settings: 100 trees, depth 4, learning rate 0.05, seed 42.

    XGBoostModel.fit_predict   the fixed model of Table 2
    XGBoostModel.tune          nested tuning (Appendix A7): one of 32 settings chosen inside the training
                               countries only; compared with the fixed settings in evaluation.py

Same interface as linear_models.LinearModel: fit_predict(X_train, y_train, X_test).
"""

import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, mean_squared_error
from xgboost import XGBClassifier, XGBRegressor

FIXED = dict(n_estimators=100, max_depth=4, learning_rate=0.05)

# The 32 settings of the nested tuning: depth x learning rate x trees x minimum child weight.
GRID = [
    dict(max_depth=depth, learning_rate=rate, n_estimators=trees, min_child_weight=weight)
    for depth, rate, trees, weight in itertools.product([2, 3, 4, 6], [0.03, 0.1], [100, 300], [1, 20])
]


class XGBoostModel:
    """XGBoost classifier (q5.4) or regressor (S), with fixed or given settings.

    Parameters
    ----------
    is_count : bool
        True for S (regression), False for q5.4 (classification).
    params : dict, optional
        Settings; FIXED if omitted.
    seed : int
        Random seed of the trees.
    """

    def __init__(self, is_count, params=None, seed=42):
        self.is_count = is_count
        self.params = dict(FIXED if params is None else params)
        self.seed = seed

    def build(self):
        """A fresh, unfitted XGBoost estimator."""
        if self.is_count:
            return XGBRegressor(random_state=self.seed, n_jobs=1, **self.params)
        return XGBClassifier(random_state=self.seed, eval_metric="logloss", n_jobs=1, **self.params)

    def fit_predict(self, X_train, y_train, X_test):
        """Fit on the training countries; return predictions (probability of yes, or S) for the test ones."""
        model = self.build().fit(X_train, y_train)
        return model.predict(X_test) if self.is_count else model.predict_proba(X_test)[:, 1]

    @staticmethod
    def tune(X, y, folds, test_fold, is_count, n_jobs=-1):
        """Choose a setting of GRID for one outer fold, using only its nine training folds.

        Each training fold is left out in turn as validation (whole countries again); the setting with the
        lowest mean validation loss (log-loss, or squared error for S) wins. Log-loss rather than AUC,
        because it scores calibration as well as ranking.
        """

        def validation_loss(validation_fold, cell):
            train = np.where((folds.fold != test_fold) & (folds.fold != validation_fold))[0]
            valid = np.where(folds.fold == validation_fold)[0]
            prediction = XGBoostModel(is_count, GRID[cell]).fit_predict(X[train], y[train], X[valid])
            loss = mean_squared_error(y[valid], prediction) if is_count else log_loss(y[valid], prediction)
            return cell, loss

        tasks = [(v, c) for v in range(10) if v != test_fold for c in range(len(GRID))]
        losses = pd.DataFrame(
            Parallel(n_jobs=n_jobs)(delayed(validation_loss)(v, c) for v, c in tasks),
            columns=["cell", "loss"],
        )
        return GRID[int(losses.groupby("cell")["loss"].mean().idxmin())]
