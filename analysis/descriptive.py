"""Descriptive statistics: who is in the sample and how they answer, before any model.

Step 3 of 10.
    Before      eda.py showed that the response style runs through the answers.
    Question    who is in the sample, how do countries differ, and is the response style a coherent
                measure (do people who tick much in one question tick much in the others)?
    Outcome     countries differ widely in S and in the response style; Cronbach's alpha of the
                response style 0.56.
    Next        targets.py asks how much of each target lies between countries.

    by_country             respondents, share willing (q5.4), mean S and mean response style per country
    target_summary         distribution of the two targets, and the share of yes of each of the nine Q5
                           options (slide: q5.4 is one of nine, chosen by 40%)
    predictor_summary      for each predictor: respondents with a real answer, mean (share of yes for boxes)
    response_style_summary distribution of the response style, its reliability (Cronbach's alpha) and the
                           mean correlation between the five battery counts
    country_share          eta squared: share of a variable's variance that lies between countries (used
                           by targets.py)

Cronbach's alpha of the response style (TR Section 3.7): the five battery counts (Q1, Q2, Q3, Q4, Q6) are
treated as its parts. alpha = k / (k - 1) * (1 - sum of part variances / variance of the total), k = 5,
computed on counts centred within each country so that country differences do not inflate it. A high alpha
means that respondents who tick many boxes in one question tick many in the others. TR: 0.56.
Alpha only summarises the correlations between the parts: the mean correlation between the five centred
counts is also reported (0.27, from 0.12 to 0.45).

Run `python descriptive.py`.
"""

import numpy as np
import pandas as pd

from dataset import PREDICTORS, Q5_ITEMS, RESPONSE_STYLE_ITEMS, Survey, save

BATTERIES = {"Q1": "q1.", "Q2": "q2.", "Q3": "q3.", "Q4": "q4_total.", "Q6": "q6."}


def country_share(values, country):
    """Eta squared: share of the variance of values that lies between countries (0-1)."""
    values = np.asarray(values, float)
    grand_mean = values.mean()
    between = sum(
        (country == c).sum() * (values[country == c].mean() - grand_mean) ** 2 for c in np.unique(country)
    )
    return between / ((values - grand_mean) ** 2).sum()


def by_country(survey):
    """One row per country: respondents, share willing (q5.4), mean S, mean response style."""
    frame = pd.DataFrame(
        {
            "country": survey.country,
            "q5.4": survey.targets["q5.4"],
            "S": survey.targets["S"],
            "response_style": survey.response_style(),
        }
    )
    return frame.groupby("country").agg(
        respondents=("S", "size"),
        share_willing_q54=("q5.4", "mean"),
        mean_S=("S", "mean"),
        mean_response_style=("response_style", "mean"),
    )


def target_summary(survey):
    """Share of yes for q5.4; mean, standard deviation and distribution (0-9) of S."""
    y, s = survey.targets["q5.4"], survey.targets["S"]
    rows = [dict(target="q5.4", statistic="share of yes", value=y.mean())]
    rows += [
        dict(target="S", statistic=name, value=value) for name, value in [("mean", s.mean()), ("sd", s.std())]
    ]
    rows += [dict(target="S", statistic=f"share with S = {k}", value=(s == k).mean()) for k in range(10)]
    rows += [
        dict(target=item, statistic="share of yes (Q5 option)", value=survey.frame[item].astype(float).mean())
        for item in Q5_ITEMS
    ]
    return pd.DataFrame(rows)


def predictor_summary(survey):
    """For each predictor: respondents with a real answer (codes outside the scale excluded) and mean."""
    values = survey.clean_values()
    return pd.DataFrame({"answered": values.notna().sum(), "mean": values.mean()}).rename_axis("predictor")


def battery_counts(survey):
    """Boxes ticked in each of the five batteries (Q1, Q2, Q3, Q4, Q6), centred within country."""
    parts = np.column_stack(
        [
            survey.frame[[i for i in RESPONSE_STYLE_ITEMS if i.startswith(prefix)]]
            .astype(float)
            .fillna(0)
            .sum(axis=1)
            for prefix in BATTERIES.values()
        ]
    )
    return parts - pd.DataFrame(parts).groupby(survey.country).transform("mean").values


def cronbach_alpha(survey):
    """Cronbach's alpha of the response style, from the five battery counts centred within country."""
    centred = battery_counts(survey)
    k = centred.shape[1]
    return k / (k - 1) * (1 - centred.var(axis=0, ddof=1).sum() / centred.sum(axis=1).var(ddof=1))


def count_correlations(survey):
    """Mean, minimum and maximum Pearson correlation between the five centred battery counts."""
    corr = np.corrcoef(battery_counts(survey).T)
    off = corr[~np.eye(len(corr), dtype=bool)]
    return off.mean(), off.min(), off.max()


def response_style_summary(survey):
    """Mean, standard deviation, quartiles, country share and Cronbach's alpha of the response style."""
    style = survey.response_style()
    mean_r, min_r, max_r = count_correlations(survey)
    return pd.DataFrame(
        {
            "value": {
                "boxes counted": len(RESPONSE_STYLE_ITEMS),
                "mean": style.mean(),
                "sd": style.std(),
                "first quartile": np.quantile(style, 0.25),
                "median": np.median(style),
                "third quartile": np.quantile(style, 0.75),
                "country share (eta squared)": country_share(style, survey.country),
                "Cronbach's alpha, within countries": cronbach_alpha(survey),
                "mean correlation between the five counts, within countries": mean_r,
                "lowest correlation between two counts": min_r,
                "highest correlation between two counts": max_r,
            }
        }
    )


def main():
    """Print and save the descriptive tables."""
    survey = Survey()
    print(f"N = {len(survey)}, countries = {len(np.unique(survey.country))}, predictors = {len(PREDICTORS)}")
    save(by_country(survey), "descriptive_by_country")
    save(target_summary(survey), "descriptive_targets")
    save(predictor_summary(survey), "descriptive_predictors")
    save(response_style_summary(survey), "descriptive_response_style")


if __name__ == "__main__":
    main()
