"""Error analysis: where does the model fail? (TR Section 4.4, Appendix A10)

Step 10 of 10.
    Before      evaluation.py found the best model and its overall score.
    Question    is any group of people predicted worse, and how well are countries predicted?
    Outcome     no group is clearly worse (4 of 44 tests, about what chance gives); countries come in
                the right order (rho about 0.84) but their levels are pulled towards the average.
    Next        figures.py draws the figures of the TR and the ELSA report from these results.

Both parts use out-of-country predictions: each respondent is predicted by the model that did not see
their country (XGBoost on the 64 predictors, frozen folds).

    errors_by_group     is any demographic group predicted worse than everyone? A group differs if its
                        score differs from the overall score by at least 0.02 AND its 95% bootstrap interval
                        excludes 0. The bootstrap resamples whole countries (1,000 times), because people
                        of one country are not independent (cluster bootstrap: Field & Welsh, 2007,
                        JRSS B 69(3)). Groups under 300 people are not tested.
                        Expected by chance: the interval is a 95% confidence interval, so for a group
                        that is really no different it still excludes 0 in 5% of tests; over n tests
                        about 0.05 x n groups are flagged by chance alone. Only the 95% level is a
                        convention (the standard one); the 0.02 condition makes chance flags rarer still,
                        so 0.05 x n is an upper bound. Flags are not independent: the same group can be
                        flagged for both targets.
                        TR: 4 of 66 tests (three targets), about 3.3 by chance. With q5.4 and S only:
                        the same four groups, 4 of 44 tests, about 2.2 by chance (probability of 4 or
                        more by chance alone, binomial: 0.18).
                        Literature for each part of the rule:
                          0.02     the same practical threshold as the decision rule (evaluation.py).
                          cluster  people of one country share its level, so resampling people would
                                   understate the uncertainty; whole countries are resampled (Field &
                                   Welsh, 2007). With 27 clusters the pairs cluster bootstrap can be
                                   somewhat too liberal (Cameron, Gelbach & Miller, 2008, Review of
                                   Economics and Statistics 90(3): standard methods over-reject with
                                   5-30 clusters), so flags are read with care.
                          chance   no correction for multiple tests (e.g. Bonferroni): the group tests
                                   are exploratory, they lead to no single confirmatory decision, and
                                   Bender & Lange (2001, Journal of Clinical Epidemiology 54(4)) require
                                   adjustment in confirmatory studies; instead the number expected by
                                   chance is reported next to the number flagged.
                          300      a floor of this thesis, not from the literature. By the Hanley &
                                   McNeil (1982, Radiology 143(1)) standard error of the AUC, a group of
                                   300 (40% yes, AUC 0.71) has SE 0.031, a 95% interval of +/- 0.06:
                                   smaller groups could not show a 0.02 difference at all.
    errors_by_country   observed against predicted country means: order (Spearman) and level (spread,
                        Lin's concordance: Lin, 1989, Biometrics 45(1), agreement with the 45-degree
                        line, so it is 1 only if predicted and observed means are equal).
                        TR: right order (rho 0.83-0.85), levels shrunk towards the
                        average.
    country_spreads     how far apart each model puts the countries: spread (max - min) of the predicted
                        country means, for the models of Table 2, against the observed spread. It shows
                        where the country level a model sees comes from. TR A10 (on S >= 5, dropped
                        here): 8 points with the demographics, 30 with demographics and response style,
                        24 with the 64 variables, against 83 observed. Here on q5.4 and S (after the TR).

Run `python error_analysis.py` (about 4 minutes).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

from dataset import Survey, save
from evaluation import calibration, cross_validate, lin_concordance, linear_models, rank_correlation
from nonlinear_models import XGBoostModel
from validation import CountryFolds

MIN_DIFFERENCE = 0.02
MIN_GROUP_SIZE = 300
N_BOOTSTRAP = 1000


def _score(y, prediction, is_count):
    """AUC for q5.4; standard R2 inside a group for S (the group's own mean as reference)."""
    return r2_score(y, prediction) if is_count else roc_auc_score(y, prediction)


def out_of_country_predictions(survey, target):
    """Out-of-country predictions of XGBoost on the 64 predictors (frozen folds), for every respondent."""
    y, is_count = survey.targets[target], survey.is_count(target)
    _, prediction = cross_validate(
        XGBoostModel(is_count), survey.predictors(), y, CountryFolds.frozen(survey), is_count
    )
    return y, prediction


def errors_by_group(y, prediction, is_count, groups, country, rng):
    """One row per demographic group: size, score, difference from overall, calibration, bootstrap interval.

    y, prediction: observed values and out-of-country predictions for all respondents;
    groups: dict variable -> array of group labels (Survey.group_labels()); country: country of each row;
    rng: numpy Generator, shared by the targets in order (seed 42).
    """
    countries = np.unique(country)
    rows_of = {c: np.where(country == c)[0] for c in countries}
    resamples = [
        np.concatenate([rows_of[c] for c in rng.choice(countries, len(countries))])
        for _ in range(N_BOOTSTRAP)
    ]
    overall = _score(y, prediction, is_count)
    rows = []
    for variable, labels in groups.items():
        for group in pd.unique(labels):
            inside = labels == group
            row = dict(
                variable=variable,
                group=group,
                n=int(inside.sum()),
                calibration=calibration(y[inside], prediction[inside]),
            )
            if inside.sum() >= MIN_GROUP_SIZE:
                row["score"] = _score(y[inside], prediction[inside], is_count)
                row["difference"] = row["score"] - overall
                differences = []
                for rows_drawn in resamples:
                    group_drawn = inside[rows_drawn]
                    if group_drawn.sum() < 30 or (
                        not is_count and len(np.unique(y[rows_drawn][group_drawn])) < 2
                    ):
                        continue
                    differences.append(
                        _score(y[rows_drawn][group_drawn], prediction[rows_drawn][group_drawn], is_count)
                        - _score(y[rows_drawn], prediction[rows_drawn], is_count)
                    )
                low, high = np.percentile(differences, [2.5, 97.5])
                row.update(
                    ci_low=low,
                    ci_high=high,
                    differs=bool(abs(row["difference"]) >= MIN_DIFFERENCE and (low > 0 or high < 0)),
                )
            rows.append(row)
    return pd.DataFrame(rows), overall


def errors_by_country(y, prediction, is_count, country):
    """Per country: observed and predicted mean, level error, and the score inside the country.

    Returns the table and a summary: Spearman rho and Lin's concordance of the country means, observed and
    predicted spread (max - min), and the median score inside a country.
    """
    rows = []
    for c in np.unique(country):
        inside = country == c
        rows.append(
            dict(
                country=c,
                n=int(inside.sum()),
                observed=y[inside].mean(),
                predicted=prediction[inside].mean(),
                level_error=prediction[inside].mean() - y[inside].mean(),
                score_inside=_score(y[inside], prediction[inside], is_count),
            )
        )
    table = pd.DataFrame(rows)
    summary = dict(
        spearman=rank_correlation(table.observed, table.predicted),
        lin_concordance=lin_concordance(table.observed, table.predicted),
        observed_spread=table.observed.max() - table.observed.min(),
        predicted_spread=table.predicted.max() - table.predicted.min(),
        median_score_inside=table.score_inside.median(),
    )
    return table, summary


def country_spreads(survey, target, xgboost_prediction):
    """Observed and predicted spread of the country means, for each model of Table 2.

    xgboost_prediction: the out-of-country predictions of XGBoost on the 64 predictors (already computed in
    main, so they are not fitted twice). The linear models are fitted here on the same frozen folds.
    """
    y, is_count = survey.targets[target], survey.is_count(target)
    folds = CountryFolds.frozen(survey)
    predictions = {
        name: cross_validate(model, X, y, folds, is_count)[1]
        for name, (model, X) in linear_models(survey, is_count).items()
    }
    predictions["64 variables, XGBoost"] = xgboost_prediction

    def spread(values):
        means = pd.Series(values).groupby(survey.country).mean()
        return means.max() - means.min()

    rows = [dict(target=target, model="observed", spread_of_country_means=spread(y))]
    rows += [
        dict(target=target, model=name, spread_of_country_means=spread(prediction))
        for name, prediction in predictions.items()
    ]
    return pd.DataFrame(rows)


def main():
    """Print and save the errors by group and by country for both targets."""
    survey = Survey()
    groups, rng = survey.group_labels(), np.random.default_rng(42)
    by_group, by_country, country_tables, spreads = [], [], [], []
    for target in survey.targets:
        is_count = survey.is_count(target)
        y, prediction = out_of_country_predictions(survey, target)
        table, overall = errors_by_group(y, prediction, is_count, groups, survey.country, rng)
        table.insert(0, "target", target)
        by_group.append(table)
        countries, summary = errors_by_country(y, prediction, is_count, survey.country)
        countries.insert(0, "target", target)
        country_tables.append(countries)
        by_country.append(dict(target=target, overall=overall, **summary))
        spreads.append(country_spreads(survey, target, prediction))
    by_group = pd.concat(by_group)
    save(pd.concat(spreads), "error_analysis_country_spreads")
    save(by_group, "error_analysis_by_group")
    save(pd.concat(country_tables), "error_analysis_country_means")
    save(pd.DataFrame(by_country), "error_analysis_by_country")
    tested = by_group.dropna(subset=["differs"])
    print(
        f"\ngroup tests: {len(tested)}; meeting the rule: {int(tested.differs.sum())}; "
        f"expected by chance (95% confidence intervals, 5% of tests): {0.05 * len(tested):.1f}"
    )


if __name__ == "__main__":
    main()
