"""Evaluation: metrics, the decision rule, and the scores of the linear and non-linear models.

Step 9 of 10.
    Before      the models (steps 6-7) and the folds (step 8).
    Question    which model is better, by a rule fixed before the tests?
    Outcome     Table 2: adding the response style to the demographics passes the rule for both targets
                (+0.133 AUC, +0.246 R2). Beyond demographics + response style XGBoost on the 64
                variables does not pass (+0.007 AUC, +0.021 R2 with p = 0.08); the linear model on the
                64 variables is ahead of XGBoost, by less than 0.02.
    Next        error_analysis.py: where does the model still fail?

1. Metrics (TR Section 3.5, Appendix A5)
    q5.4 is scored with the AUC: the chance that a random "yes" respondent gets a higher predicted
    probability than a random "no" respondent (0.5 = chance, 1 = perfect ranking).
    S is scored with
        the out-of-sample R2: share of the squared error removed with respect to predicting, for everyone,
            the mean of S in the TRAINING countries, the best constant a model could use for an unseen
            country (0 = no better than that mean; it can be negative);
        the MAE: mean absolute error in options, easy to read.
    The standard R2 uses the mean of the TEST countries as reference, which a model cannot know for an
    unseen country; it is kept only for comparison (0.176 against 0.278).
    Literature: scoring a prediction against the historical (training) mean is the out-of-sample R2 of
    Campbell & Thompson (2008, Review of Financial Studies 21(4), 1509-1531).

2. Decision rule (TR Section 3.4), fixed before the tests
    A model or variable counts as an improvement only if, over the 10 folds, the mean paired gain is at
    least 0.02 AND the exact Wilcoxon signed-rank test gives p < 0.05. Both conditions, because each
    answers a different question:
        is the gain large enough to matter?   minimum gain 0.02 (AUC, or out-of-sample R2 for S)
            A statistically significant difference can be too small to matter; NHST is often read as if
            significance implied practical significance, which it does not (Benavoli et al., 2017,
            JMLR 18(77), Sec. 1 and 2.1; Wasserstein & Lazar, 2016, The American Statistician 70(2)).
            Benavoli et al. (Sec. 3.1) treat two classifiers whose accuracies differ by less than 1% as
            practically equivalent (a "region of practical equivalence", ROPE, after Kruschke) and add
            (footnote 3) that other domains may need another value; the analyst sets it. 0.02 is this
            thesis's choice, twice their 1%: an AUC is not an accuracy, and with 10 folds of whole
            countries the scores vary a lot from fold to fold (demographics + response style: AUC sd
            0.029 over the folds, from 0.63 to 0.74; R2 sd 0.057), so a smaller mean gain would be
            small against that variation.
        is the gain consistent over the folds?   exact Wilcoxon signed-rank test, p < 0.05
            Demsar (2006, JMLR 7, Sec. 3.1.3) recommends the Wilcoxon signed-ranks test to compare two
            classifiers: it needs no normality and is less affected by outliers than the paired t-test.
            "Exact" because with 10 pairs the normal approximation is poor.
        limit, stated honestly
            Demsar recommends the test across independent DATA SETS (Sec. 3); on folds of one data set
            the scores are dependent, because training sets overlap, and tests underestimate the
            variance (Dietterich, 1998, Neural Computation 10(7); Nadeau & Bengio, 2003, Machine
            Learning 52(3); Benavoli et al., 2017, Sec. 2). Here each fold tests different countries, so
            the test parts are disjoint groups, but the training parts still share eight of nine folds.
            The p-value is therefore approximate and on the liberal side: this is one more reason for the
            minimum gain, which does not depend on the variance estimate.

3. Linear models (linear_models.py)
    linear_scores        demographics; demographics + response style; 64 variables
    linearity_check      the response style as a straight line against ten classes, a cubic spline and
                         XGBoost (added after the TR): none passes the rule
    q7_encoding_check    the 64-variable linear model with each Q7 rating one-hot (every answer, "don't
                         know" included, its own 0/1 column) instead of a number plus a "don't know" flag
                         (added after the TR): q5.4 0.699 -> 0.699, S 0.293 -> 0.293, the rule is not passed
    cap_check            the response style counted in other ways that account for the answer caps (Q2, Q3,
                         Q6 at most three boxes, Q4 at most four, Q1 none), each with the demographics
                         (added after the TR): no version passes the rule against the plain count of 43
                         boxes; the five counts as separate predictors gain +0.005 AUC and +0.016 R2
    dont_know_check      Table 2 without the 744 respondents who answered "don't know" to Q5 (coded as
                         "no" on q5.4, like everyone who did not tick it; added after the TR): every score
                         drops by 0.005 to 0.013, and the order and the gaps between the models are unchanged

4. Non-linear models (nonlinear_models.py)
    nonlinear_scores     XGBoost on demographics; XGBoost on 64 variables
    tuning_check         nested tuning against the fixed settings (Appendix A7; slow)
    overfitting_check    AUC on the training countries and on the test countries (Appendix A8)

5. Table 2: the five models side by side, MAE for S, and the decision rule between them.

Run `python evaluation.py` (about 5 minutes) or `python evaluation.py --tuning` (hours).
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import SplineTransformer

from dataset import CATEGORICAL, PREDICTORS, Q7_ITEMS, RESPONSE_STYLE_ITEMS, Survey, save
from descriptive import BATTERIES
from linear_models import LinearModel
from nonlinear_models import XGBoostModel
from validation import CountryFolds, out_of_fold_predictions

MIN_GAIN = 0.02
ALPHA = 0.05


# =================================================================== 1. metrics
def auc(y_true, y_score):
    """Area under the ROC curve of predicted probabilities y_score for a 0/1 target."""
    return roc_auc_score(y_true, y_score)


def r2_out_of_sample(y_true, y_pred, training_mean):
    """1 - SSE(model) / SSE(predicting the training mean for everyone)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    reference = ((y_true - training_mean) ** 2).sum()
    return 1 - ((y_true - y_pred) ** 2).sum() / reference


def r2_standard(y_true, y_pred):
    """Standard R2, with the mean of the scored rows as reference (for comparison only)."""
    return r2_score(y_true, y_pred)


def mae(y_true, y_pred):
    """Mean absolute error, in the unit of the target (options for S)."""
    return mean_absolute_error(y_true, y_pred)


def fold_score(y_true, y_pred, is_count, training_mean=None):
    """The main metric of a fold: AUC for q5.4, out-of-sample R2 for S."""
    if is_count:
        return r2_out_of_sample(y_true, y_pred, training_mean)
    return auc(y_true, y_pred)


def calibration(y_true, y_pred):
    """Mean prediction minus mean observation: > 0 means the model predicts too much."""
    return float(np.mean(y_pred) - np.mean(y_true))


def rank_correlation(first, second):
    """Spearman rank correlation: do two sets of values put the units in the same order?"""
    return float(spearmanr(first, second).statistic)


def lin_concordance(observed, predicted):
    """Lin's concordance correlation: agreement in level and order (1 only if predicted == observed)."""
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    covariance = np.mean((observed - observed.mean()) * (predicted - predicted.mean()))
    return 2 * covariance / (observed.var() + predicted.var() + (observed.mean() - predicted.mean()) ** 2)


# =================================================================== 2. scores and decision rule
def cross_validate(model, X, y, folds, is_count):
    """Out-of-fold predictions (validation.py) and the 10 fold scores (AUC or out-of-sample R2)."""
    predictions = out_of_fold_predictions(model, X, y, folds)
    scores = [
        fold_score(y[test], predictions[test], is_count, y[train].mean()) for train, test in folds.split()
    ]
    return np.array(scores), predictions


def decision_rule(score_after, score_before):
    """Compare two models fold by fold: mean gain, folds improved, exact Wilcoxon p, rule passed."""
    score_after, score_before = np.asarray(score_after), np.asarray(score_before)
    gain = score_after - score_before
    p_value = wilcoxon(score_after, score_before, method="exact").pvalue
    return dict(
        mean_gain=gain.mean(),
        folds_improved=int((gain > 0).sum()),
        wilcoxon_p=p_value,
        passes=bool(gain.mean() >= MIN_GAIN and p_value < ALPHA),
    )


def _score_models(models, survey, folds):
    """Fold scores of named models on both targets: {target: {name: scores}}, plus MAE rows for S."""
    scores, rows = {}, []
    for target, y in survey.targets.items():
        is_count = survey.is_count(target)
        scores[target] = {}
        for name, (model, X) in models(survey, is_count).items():
            fold_scores, predictions = cross_validate(model, X, y, folds, is_count)
            scores[target][name] = fold_scores
            row = dict(
                target=target, model=name, score=fold_scores.mean(), sd_over_folds=fold_scores.std(ddof=1)
            )
            if is_count:
                row["mae"] = np.mean([mae(y[test], predictions[test]) for _, test in folds.split()])
            rows.append(row)
    return scores, pd.DataFrame(rows)


# =================================================================== 3. linear models
def linear_models(survey, is_count):
    """The linear models of Table 2: name -> (model, design matrix or function of the training rows)."""
    return {
        "demographics, linear": (LinearModel(is_count), survey.demographics()),
        "demographics + response style, linear": (
            LinearModel(is_count),
            survey.demographics_and_response_style(),
        ),
        "64 variables, linear": (LinearModel(is_count, max_iter=5000), survey.linear_design),
    }


def linear_scores(survey, folds):
    """Out-of-country scores of the linear models."""
    return _score_models(linear_models, survey, folds)


def linearity_check(survey, folds):
    """The response style as a straight line against ten classes, a cubic spline and XGBoost.

    If a free shape beat the straight line, the linear reference model would underrate the response style.
    The class edges (deciles) and spline knots come from the response style of all respondents: they use
    only how the predictor is distributed, never the target, so nothing about the test countries' answers
    to Q5 enters the training.
    """
    style, demo = survey.response_style(), survey.demographics()
    edges = np.unique(np.quantile(style, np.linspace(0, 1, 11))[1:-1])
    classes = pd.get_dummies(np.digitize(style, edges), drop_first=True).astype(float).values
    spline = SplineTransformer(n_knots=5, degree=3).fit_transform(style.reshape(-1, 1))
    rows = []
    for target, y in survey.targets.items():
        is_count = survey.is_count(target)
        line, _ = cross_validate(LinearModel(is_count), np.column_stack([demo, style]), y, folds, is_count)
        for name, model, X in [
            ("ten classes", LinearModel(is_count), np.column_stack([demo, classes])),
            ("cubic spline", LinearModel(is_count), np.column_stack([demo, spline])),
            ("XGBoost", XGBoostModel(is_count), np.column_stack([demo, style])),
        ]:
            scores, _ = cross_validate(model, X, y, folds, is_count)
            rows.append(
                dict(
                    target=target,
                    shape=name,
                    straight_line=line.mean(),
                    free_shape=scores.mean(),
                    **decision_rule(scores, line),
                )
            )
    return pd.DataFrame(rows)


def _onehot_q7_design(survey):
    """Survey.linear_design with every Q7 rating as dummies (first answer dropped), 'don't know' included."""
    frame = survey.frame
    parts = [
        pd.get_dummies(frame[var].astype(int).astype(str), prefix=var, drop_first=True).astype(float)
        for var in CATEGORICAL + Q7_ITEMS
    ]
    rest = [var for var in PREDICTORS if var not in CATEGORICAL + Q7_ITEMS]
    parts.append(frame[rest].astype(float))
    return pd.concat(parts, axis=1).values


def q7_encoding_check(survey, folds):
    """The 64-variable linear model with Q7 one-hot against Q7 as numbers (the TR encoding)."""
    onehot = _onehot_q7_design(survey)
    rows = []
    for target, y in survey.targets.items():
        is_count = survey.is_count(target)
        numbers, _ = cross_validate(
            LinearModel(is_count, max_iter=5000), survey.linear_design, y, folds, is_count
        )
        dummies, _ = cross_validate(LinearModel(is_count, max_iter=5000), onehot, y, folds, is_count)
        rows.append(
            dict(
                target=target,
                q7_as_numbers=numbers.mean(),
                q7_one_hot=dummies.mean(),
                **decision_rule(dummies, numbers),
            )
        )
    return pd.DataFrame(rows)


def cap_check(survey, folds):
    """Demographics + the response style counted five ways, against the plain count of the 43 boxes.

    The cap of a question is the largest count observed (Q1 has no cap: its largest count). The versions:
    the share of each question's cap, summed; the standardised count of each question, summed; Q1 only;
    the capped questions only; the five counts as five separate predictors.
    """
    counts = {
        name: survey.frame[[i for i in RESPONSE_STYLE_ITEMS if i.startswith(prefix)]]
        .astype(float)
        .fillna(0)
        .sum(axis=1)
        .values
        for name, prefix in BATTERIES.items()
    }
    plain = survey.response_style()
    assert np.allclose(plain, sum(counts.values())), "the five counts add up to the response style"
    versions = {
        "share of each question's cap, summed": sum(c / c.max() for c in counts.values()),
        "standardised count of each question, summed": sum((c - c.mean()) / c.std() for c in counts.values()),
        "Q1 only (no cap)": counts["Q1"],
        "capped questions only (Q2, Q3, Q4, Q6)": plain - counts["Q1"],
        "five counts as separate predictors": np.column_stack(list(counts.values())),
    }
    demo, rows = survey.demographics(), []
    for target, y in survey.targets.items():
        is_count = survey.is_count(target)
        base, _ = cross_validate(LinearModel(is_count), np.column_stack([demo, plain]), y, folds, is_count)
        for name, index in versions.items():
            scores, _ = cross_validate(
                LinearModel(is_count), np.column_stack([demo, index]), y, folds, is_count
            )
            rows.append(
                dict(
                    target=target,
                    version=name,
                    plain_count=base.mean(),
                    score=scores.mean(),
                    **decision_rule(scores, base),
                )
            )
    return pd.DataFrame(rows)


class _KeepRows:
    """The same folds, with some respondents left out of both the training and the test parts."""

    def __init__(self, folds, keep):
        self.folds, self.keep = folds, keep

    def split(self):
        """Yield (training rows, test rows) of the original folds, restricted to the kept respondents."""
        for train, test in self.folds.split():
            yield train[self.keep[train]], test[self.keep[test]]


def dont_know_check(survey, folds):
    """Table 2 without the respondents who answered 'don't know / not applicable' to Q5 (q5.12).

    Their q5.4 is coded 0 ('not mentioned') like a refusal; if dropping them changed the scores, the coding
    of non-response as 'no' would matter. Same frozen folds, models refitted without them.
    """
    keep = survey.frame["q5.12"].astype(float).values != 1
    kept = _KeepRows(folds, keep)
    rows = []
    for target, y in survey.targets.items():
        is_count = survey.is_count(target)
        models = {**linear_models(survey, is_count), **nonlinear_models(survey, is_count)}
        for name, (model, X) in models.items():
            everyone, _ = cross_validate(model, X, y, folds, is_count)
            without, _ = cross_validate(model, X, y, kept, is_count)
            rows.append(
                dict(
                    target=target,
                    model=name,
                    everyone=everyone.mean(),
                    without_dont_know=without.mean(),
                    difference=without.mean() - everyone.mean(),
                    dropped=int((~keep).sum()),
                )
            )
    return pd.DataFrame(rows)


# =================================================================== 4. non-linear models
def nonlinear_models(survey, is_count):
    """The XGBoost models of Table 2: name -> (model, design matrix)."""
    return {
        "demographics, XGBoost": (XGBoostModel(is_count), survey.demographics()),
        "64 variables, XGBoost": (XGBoostModel(is_count), survey.predictors()),
    }


def nonlinear_scores(survey, folds):
    """Out-of-country scores of the XGBoost models."""
    return _score_models(nonlinear_models, survey, folds)


def tuning_check(survey, folds):
    """XGBoost with nested tuning against the fixed settings, on the 64 variables (Appendix A7)."""
    X, rows = survey.predictors(), []
    for target, y in survey.targets.items():
        is_count = survey.is_count(target)
        fixed, tuned = [], []
        for k, (train, test) in enumerate(folds.split()):
            params = XGBoostModel.tune(X, y, folds, k, is_count)
            for store, model in [(fixed, XGBoostModel(is_count)), (tuned, XGBoostModel(is_count, params))]:
                prediction = model.fit_predict(X[train], y[train], X[test])
                store.append(fold_score(y[test], prediction, is_count, y[train].mean()))
            print(target, "fold", k, params, flush=True)
        rows.append(
            dict(target=target, fixed=np.mean(fixed), tuned=np.mean(tuned), **decision_rule(tuned, fixed))
        )
    return pd.DataFrame(rows)


def overfitting_check(survey, folds):
    """AUC of XGBoost on the 64 variables for q5.4, on the training countries and on the test countries."""
    X, y, rows = survey.predictors(), survey.targets["q5.4"], []
    for train, test in folds.split():
        model = XGBoostModel(is_count=False).build().fit(X[train], y[train])
        rows.append(
            dict(
                train=auc(y[train], model.predict_proba(X[train])[:, 1]),
                test=auc(y[test], model.predict_proba(X[test])[:, 1]),
            )
        )
    return pd.DataFrame(rows).mean().to_frame("q5.4 AUC, mean of 10 folds")


# =================================================================== 5. Table 2
COMPARISONS = [
    ("64 variables, XGBoost", "demographics, linear"),
    ("demographics + response style, linear", "demographics, linear"),
    ("64 variables, XGBoost", "demographics + response style, linear"),
    ("64 variables, linear", "64 variables, XGBoost"),
]


def table2(survey, folds):
    """The five models of Table 2 side by side, and the decision rule for the main comparisons."""
    linear, linear_rows = linear_scores(survey, folds)
    nonlinear, nonlinear_rows = nonlinear_scores(survey, folds)
    rows = pd.concat([linear_rows, nonlinear_rows])
    rules = []
    for target in survey.targets:
        scores = {**linear[target], **nonlinear[target]}
        for after, before in COMPARISONS:
            rules.append(
                dict(
                    target=target,
                    comparison=f"{before} -> {after}",
                    **decision_rule(scores[after], scores[before]),
                )
            )
    return rows, pd.DataFrame(rules)


def main():
    """Print and save Table 2, the linearity and overfitting checks, and (with --tuning) the tuning check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tuning", action="store_true", help="also run the nested tuning (hours)")
    args = parser.parse_args()
    survey = Survey()
    folds = CountryFolds.frozen(survey)
    rows, rules = table2(survey, folds)
    save(rows.pivot(index="model", columns="target", values="score"), "evaluation_table2_scores")
    save(rows[rows.target == "S"][["model", "mae"]].set_index("model"), "evaluation_table2_S_mae")
    save(rules, "evaluation_table2_decision_rule")
    save(linearity_check(survey, folds), "evaluation_linearity_check")
    save(q7_encoding_check(survey, folds), "evaluation_q7_encoding_check")
    save(cap_check(survey, folds), "evaluation_cap_check")
    save(dont_know_check(survey, folds), "evaluation_dont_know_check")
    save(overfitting_check(survey, folds), "evaluation_overfitting_check")
    if args.tuning:
        save(tuning_check(survey, folds), "evaluation_tuning_check")


if __name__ == "__main__":
    main()
