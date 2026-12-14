"""Validation: whole countries held out, and what knowing the country is worth (TR Sections 3.3, 4.5, A8).

Step 8 of 10.
    Before      steps 6-7 defined the models; all of them are scored on unseen countries.
    Question    is the result tied to one fold map, and what is knowing the country worth?
    Outcome     q5.4 AUC 0.691-0.707 over six country maps; 0.715 (S: 0.289) when test people come from
                countries also seen in training: knowing the country helps a little.
    Next        evaluation.py brings the scores together under the decision rule.

Every model is trained on the countries of nine folds and scored on the countries of the tenth, which it
has never seen: the question is whether the disposition can be predicted for respondents of an unseen
country. Literature: when data have a group structure, random cross-validation underestimates the
prediction error for new groups; the remedy is block cross-validation, splitting by the structure
(Roberts et al., 2017, Ecography 40(8), 913-929). Here the blocks are countries.

    CountryFolds.frozen         the frozen map of the baseline pipeline (src/split.py, StratifiedGroupKFold,
                                seed 42, stratified on q5.4): every main result uses it
    CountryFolds.new_map        the same procedure with another seed: is the result tied to one map?
    CountryFolds.random_people  a random split of people, test countries also seen in training: the gap
                                with the country map is what knowing the country is worth
    out_of_fold_predictions     each respondent predicted by the model that did not see their fold

    fold_map_robustness         XGBoost on the 64 variables over the frozen map, five other maps and the
                                random split of people. TR: q5.4 0.691-0.707 over maps; 0.715 random split.

Run `python validation.py` (about 5 minutes).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from dataset import Survey, save

N_FOLDS = 10


class CountryFolds:
    """A map from respondent to fold (0-9); split() yields the (train, test) row indices of each fold.

    Parameters
    ----------
    fold_of_row : array of int
        The fold of each respondent.
    name : str
        A label for tables ("frozen", "seed1", ...).
    """

    def __init__(self, fold_of_row, name):
        self.fold = np.asarray(fold_of_row)
        self.name = name
        assert set(np.unique(self.fold)) == set(range(N_FOLDS))

    @classmethod
    def frozen(cls, survey):
        """The frozen map of the baseline pipeline: every country in exactly one fold."""
        return cls(survey.fold, "frozen")

    @classmethod
    def new_map(cls, survey, seed):
        """Another country-to-fold map, drawn like the frozen one with a different seed (TR A8)."""
        fold = np.full(len(survey), -1)
        splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for k, (_, test) in enumerate(
            splitter.split(survey.frame, survey.targets["q5.4"], groups=survey.country)
        ):
            fold[test] = k
        return cls(fold, f"seed{seed}")

    @classmethod
    def random_people(cls, survey, seed=42):
        """A random split of people, stratified on q5.4: test countries are also seen in training."""
        fold = np.full(len(survey), -1)
        y = survey.targets["q5.4"]
        for k, (_, test) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(y, y)):
            fold[test] = k
        return cls(fold, "random split of people")

    def split(self):
        """Yield (training rows, test rows) for each of the 10 folds."""
        for k in range(N_FOLDS):
            yield np.where(self.fold != k)[0], np.where(self.fold == k)[0]

    def countries_never_shared(self, country):
        """True if no country has respondents in two folds (always true for country maps)."""
        return all(len(np.unique(self.fold[country == c])) == 1 for c in np.unique(country))

    def describe(self, country):
        """One row per fold: respondents and the countries in it."""
        return pd.DataFrame(
            [
                dict(
                    fold=k,
                    respondents=int((self.fold == k).sum()),
                    countries=", ".join(sorted(np.unique(country[self.fold == k]))),
                )
                for k in range(N_FOLDS)
            ]
        )


def out_of_fold_predictions(model, X, y, folds):
    """Fit model on each training part and predict the held-out part.

    model is any object with fit_predict(X_train, y_train, X_test) (LinearModel, XGBoostModel); X is a
    matrix, or a function train_rows -> matrix when the encoding uses the training rows (the Q7 means of
    Survey.linear_design). Returns one prediction per respondent.
    """
    predictions = np.empty(len(y))
    for train, test in folds.split():
        design = X(train) if callable(X) else X
        predictions[test] = model.fit_predict(design[train], y[train], design[test])
    return predictions


def fold_map_robustness(survey, seeds=(1, 2, 3, 4, 5)):
    """Mean score of XGBoost on the 64 variables for the frozen map, other maps and the random split."""
    # imported here because evaluation.py itself uses this module
    from evaluation import cross_validate
    from nonlinear_models import XGBoostModel

    maps = [CountryFolds.frozen(survey)] + [CountryFolds.new_map(survey, seed) for seed in seeds]
    maps.append(CountryFolds.random_people(survey))
    rows = []
    for folds in maps:
        for target, y in survey.targets.items():
            is_count = survey.is_count(target)
            scores, _ = cross_validate(XGBoostModel(is_count), survey.predictors(), y, folds, is_count)
            rows.append(dict(split=folds.name, target=target, xgboost_64=scores.mean()))
    return pd.DataFrame(rows).pivot(index="split", columns="target", values="xgboost_64")


def main():
    """Print and save the frozen fold map and the robustness over fold maps."""
    survey = Survey()
    frozen = CountryFolds.frozen(survey)
    print("every country in exactly one fold:", frozen.countries_never_shared(survey.country))
    save(frozen.describe(survey.country), "validation_frozen_folds")
    save(fold_map_robustness(survey), "validation_fold_maps")


if __name__ == "__main__":
    main()
