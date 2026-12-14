"""Feature importance: which variables drive the prediction, and what they add beyond the response style.

Step 5 of 10.
    Before      targets.py defined what is predicted; eda.py showed the response style matters.
    Question    which variables drive the prediction of q5.4 for an unseen country, and does any of
                them add something once demographics and the response style are known?
    Outcome     recommendations from friends (q6.2) rank first in every seed, but beyond demographics
                and the response style it adds +0.006 AUC for q5.4, below the decision rule; for q5.4
                neither the 64 variables in XGBoost (+0.007) nor in the linear model (+0.013) pass it.
                For S, only the 64 variables in the linear model pass (+0.036 out-of-sample R2).
    Uses        the models (steps 6-7), the country folds (step 8) and the metrics and rule (step 9);
                the scripts are numbered by topic, the imports bring them in.
    Next        linear_models.py: does a simple model already do the work?

Two steps (TR Sections 3.6 and 4.2):

    permutation_importance   XGBoost on the 64 variables for q5.4. Importance of a variable = loss of AUC
                             on the held-out countries when its values are shuffled. For S (added after
                             the TR) the same with XGBoost in regression and the loss of R2. A column of
                             random noise is added: a variable counts only if it beats the noise.
                             Repeated over 20 seeds (each seed changes the fold map, the model and the
                             noise), and the ranking is summarised. TR: recommendations from friends (q6.2)
                             first every time.
    beyond_response_style    does a variable add anything once demographics and the response style are in
                             the model? q6.2 on its own (the response style then counts the other 42 boxes,
                             so q6.2 is not counted twice), and the 64 variables (XGBoost and linear).
                             TR: q6.2 +0.006 AUC, below the rule; 64 variables +0.007 AUC for q5.4.

Permutation importance rather than SHAP: it is computed on countries the model did not see, so it
measures what helps prediction for an unseen country, which is the research question.
Literature: permutation importance, the loss of accuracy when a variable's values are shuffled, comes
from Breiman (2001, Machine Learning 45, 5-32); adding a random "probe" variable and keeping only the
variables ranked above it is the method of Stoppiglia, Dreyfus, Dubois & Oussar (2003, JMLR 3).

Run `python feature_importance.py` (about 5 minutes) or `python feature_importance.py --permutation`
(adds the 20 seeds for each target, about 5 minutes on 12 cores).
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance as sklearn_permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

from dataset import PREDICTORS, Survey, save
from evaluation import cross_validate, decision_rule
from linear_models import LinearModel
from nonlinear_models import XGBoostModel
from validation import CountryFolds

N_SEEDS = 20


# ------------------------------------------------------------------ permutation importance
def permutation_importance(survey, target, seed, n_repeats=3):
    """Permutation importance of the 64 predictors and a noise column, for one seed."""
    y = survey.targets[target]
    is_count = survey.is_count(target)
    noise = np.random.default_rng(seed).standard_normal(len(survey))
    names = list(PREDICTORS) + ["_noise"]
    X = np.column_stack([survey.columns(PREDICTORS), noise])
    model = XGBoostModel(is_count=is_count, seed=seed)
    scoring = "r2" if is_count else "roc_auc"
    importances = []
    for train, test in StratifiedGroupKFold(10, shuffle=True, random_state=seed).split(
        X, y, groups=survey.country
    ):
        fitted = model.build().fit(X[train], y[train])
        importances.append(
            sklearn_permutation_importance(
                fitted, X[test], y[test], scoring=scoring, n_repeats=n_repeats, random_state=seed, n_jobs=1
            ).importances_mean
        )
    importance = pd.Series(np.mean(importances, axis=0), index=names)
    return pd.DataFrame(
        dict(
            seed=seed,
            predictor=names,
            importance=importance.values,
            rank=importance.rank(ascending=False).values,
            beats_noise=importance.values > importance["_noise"],
        )
    )


def importance_over_seeds(survey, target="q5.4", seeds=range(N_SEEDS)):
    """Mean importance over the seeds, times ranked first and times above the noise; top 10."""
    runs = pd.concat(
        Parallel(n_jobs=-1)(delayed(permutation_importance)(survey, target, seed) for seed in seeds)
    )
    summary = (
        runs.groupby("predictor")
        .agg(
            mean_importance=("importance", "mean"),
            times_first=("rank", lambda r: int((r == 1).sum())),
            times_beats_noise=("beats_noise", "sum"),
        )
        .sort_values("mean_importance", ascending=False)
    )
    summary.insert(0, "target", target)
    return summary.head(10)


# ------------------------------------------------------------------ beyond the response style
def beyond_response_style(survey, folds):
    """Gain of q6.2, and of the 64 variables, over demographics + response style (decision rule)."""
    rows = []
    for target, y in survey.targets.items():
        is_count = survey.is_count(target)
        linear = LinearModel(is_count)
        without_q62 = survey.demographics_and_response_style(leave_out=("q6.2",))
        base_42, _ = cross_validate(linear, without_q62, y, folds, is_count)
        plus_q62, _ = cross_validate(
            linear, np.column_stack([without_q62, survey.columns(["q6.2"])]), y, folds, is_count
        )
        rows.append(
            dict(
                target=target,
                test="+ q6.2",
                base=base_42.mean(),
                with_it=plus_q62.mean(),
                **decision_rule(plus_q62, base_42),
            )
        )
        base_43, _ = cross_validate(linear, survey.demographics_and_response_style(), y, folds, is_count)
        for name, model, X in [
            ("64 variables, XGBoost", XGBoostModel(is_count), survey.predictors()),
            ("64 variables, linear", LinearModel(is_count, max_iter=5000), survey.linear_design),
        ]:
            scores, _ = cross_validate(model, X, y, folds, is_count)
            rows.append(
                dict(
                    target=target,
                    test=name,
                    base=base_43.mean(),
                    with_it=scores.mean(),
                    **decision_rule(scores, base_43),
                )
            )
    return pd.DataFrame(rows)


def main():
    """Print and save the gains beyond the response style and (with --permutation) the importance ranking."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--permutation", action="store_true", help="also run the 20-seed permutation importance"
    )
    args = parser.parse_args()
    survey = Survey()
    save(
        beyond_response_style(survey, CountryFolds.frozen(survey)), "feature_importance_beyond_response_style"
    )
    if args.permutation:
        save(importance_over_seeds(survey), "feature_importance_permutation")
        save(importance_over_seeds(survey, "S"), "feature_importance_permutation_S")


if __name__ == "__main__":
    main()
