"""Linear models: the baseline, the reference model and the check on XGBoost (TR Sections 3.4, 4.1, 4.2).

Step 6 of 10.
    Before      feature_importance.py found that the response style carries most of what predicts.
    Question    how far do simple linear models go: demographics alone, plus the response style, and
                all 64 variables?
    Outcome     (scored in evaluation.py) q5.4 AUC 0.553 with demographics, 0.686 adding the response
                style, 0.699 with the 64 variables; S out-of-sample R2 0.010, 0.256, 0.293.
    Next        nonlinear_models.py: do trees find interactions that a linear model misses?

Logistic regression for q5.4, linear regression for S, both on standardised predictors. The logistic
regression keeps scikit-learn's default ridge (L2) penalty, C = 1: with 25,595 respondents and at most a
hundred columns it barely moves the coefficients, and it keeps the solver stable with many dummies.
Three uses:

    the baseline          six demographics only: Survey.demographics()
    the reference model   six demographics + the response style: Survey.demographics_and_response_style()
                          (one count does almost the work of 64 variables)
    the check             the same 64 predictors as XGBoost: Survey.linear_design
                          (if XGBoost's interactions mattered, it would beat this model; it does not:
                          0.693 vs 0.699 AUC for q5.4)

Linearity matters here for prediction only: a wrong shape would lower the out-of-country scores. It is
checked for the response style in evaluation.py (linearity_check): a free shape gains at most 0.0015.

Every model class of this folder has the same method, fit_predict(X_train, y_train, X_test), so
validation.out_of_fold_predictions can use any of them.
"""

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class LinearModel:
    """Standardised logistic regression (q5.4, L2 penalty C = 1) or linear regression (S).

    Parameters
    ----------
    is_count : bool
        True for S (linear regression), False for q5.4 (logistic regression).
    max_iter : int
        Iterations of the logistic solver (5,000 for the 64-variable design).
    """

    def __init__(self, is_count, max_iter=2000):
        self.is_count = is_count
        self.max_iter = max_iter

    def build(self):
        """A fresh, unfitted pipeline: standardisation, then the regression."""
        regression = LinearRegression() if self.is_count else LogisticRegression(max_iter=self.max_iter)
        return make_pipeline(StandardScaler(), regression)

    def fit_predict(self, X_train, y_train, X_test):
        """Fit on the training countries; return predictions (probability of yes, or S) for the test ones."""
        model = self.build().fit(X_train, y_train)
        return model.predict(X_test) if self.is_count else model.predict_proba(X_test)[:, 1]
