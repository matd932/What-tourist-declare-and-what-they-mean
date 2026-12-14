"""Target variables: q5.4 and S, what they measure and how much of them lies between countries.

Step 4 of 10.
    Before      descriptive.py showed large differences between countries.
    Question    what do q5.4 and S measure, and how much of them is a matter of the country, before and
                after the response style?
    Outcome     the country holds 20% of the variance of S and 8% of q5.4; net of the response style
                11% and 3%: part of the country differences is a way of answering.
    Next        feature_importance.py asks which variables drive the prediction.

Both come from Q5, "Are you prepared to change your travel habits to be more sustainable?", nine options:

    q5.4   "travel to less visited destinations", yes/no (39.6% yes): the main target, closest to overtourism
    S      number of the nine options ticked (0-9): the general disposition

The TR also used S >= 5 (at least five options). It was dropped here: it is S cut in two, so it carries
less information than S (MacCallum et al., 2002).

    agreement             how q5.4 and S go together
    country_share_table   eta squared of each target, raw and net of the response style (TR Section 4.3, A4)
    partial_pooling       the country share with partial pooling (random-intercept variance components),
                          for the countries with few respondents (Malta 499, Cyprus 500, Luxembourg 505,
                          against about 1,000 elsewhere): their means are shrunk towards the overall mean
                          in proportion to their noise (Gelman & Hill, 2007, ch. 12). After the TR. Result:
                          S 20.3% -> 20.9%, q5.4 8.2% -> 8.4%; Malta's mean S moves by 0.01 options. The
                          country share does not depend on the small countries.
    country_share_2016    the same check in 2016 (Flash Eurobarometer 432, N = 16,970, 27 countries) on the
                          four sustainability items q8c: at least one ticked (TR: 3%) and the number
                          ticked (4.4%). The country holds far less than in 2021, so the 2021 share is not
                          a stable fact about countries. After the TR for the count.

Whether the nine options share one content (tetrachoric factor structure, TR 3.7, A2) and how the response
style goes with the targets between and within countries are in eda.py.

Run `python targets.py`.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from dataset import Survey, Survey2016, save
from descriptive import country_share


# ------------------------------------------------------------------ the two targets
def agreement(survey):
    """Mean S among those willing and not willing on q5.4, and their Spearman correlation."""
    y, s = survey.targets["q5.4"], survey.targets["S"]
    return pd.DataFrame(
        {
            "value": {
                "mean S, q5.4 = yes": s[y == 1].mean(),
                "mean S, q5.4 = no": s[y == 0].mean(),
                "Spearman rho (q5.4, S)": spearmanr(y, s).statistic,
            }
        }
    )


def country_share_table(survey):
    """Eta squared of each target, raw and net of the response style.

    Net of the response style: the residual after predicting the target from the response style alone
    (logistic regression for q5.4, a straight line for S), then its country share.
    """
    style = survey.response_style()
    rows = []
    for target, y in survey.targets.items():
        y = y.astype(float)
        if survey.is_count(target):
            slope, intercept = np.polyfit(style, y, 1)
            explained = intercept + slope * style
        else:
            logit = LogisticRegression(C=1e6, max_iter=1000).fit(style.reshape(-1, 1), y)
            explained = logit.predict_proba(style.reshape(-1, 1))[:, 1]
        rows.append(
            dict(
                target=target,
                country_share=country_share(y, survey.country),
                country_share_net_of_response_style=country_share(y - explained, survey.country),
            )
        )
    return pd.DataFrame(rows)


def partial_pooling(survey):
    """Country share and shrinkage of each target under partial pooling (one-way random intercept).

    Variance components from the ANOVA estimator: tau2 = (MSB - MSW) / n0 between countries, MSW within.
    ICC = tau2 / (tau2 + MSW). Each country mean is shrunk towards the overall mean by the factor
    lambda = tau2 / (tau2 + MSW / n): close to 1 when the country has many respondents.
    """
    rows = []
    for target, y in survey.targets.items():
        frame = pd.DataFrame({"y": np.asarray(y, float), "country": survey.country})
        groups = frame.groupby("country").y
        n, means, grand = groups.size(), groups.mean(), frame.y.mean()
        k, total = len(n), len(frame)
        msb = (n * (means - grand) ** 2).sum() / (k - 1)
        msw = ((frame.y - groups.transform("mean")) ** 2).sum() / (total - k)
        n0 = (total - (n**2).sum() / total) / (k - 1)
        tau2 = (msb - msw) / n0
        shrink = tau2 / (tau2 + msw / n)
        shift = ((1 - shrink) * (means - grand)).abs()
        rows.append(
            dict(
                target=target,
                country_share_eta2=country_share(frame.y.values, survey.country),
                country_share_partial_pooling=tau2 / (tau2 + msw),
                smallest_country=n.idxmin(),
                its_respondents=int(n.min()),
                its_shrinkage_factor=shrink[n.idxmin()],
                largest_shift_of_a_country_mean=shift.max(),
            )
        )
    return pd.DataFrame(rows)


def country_share_2016(survey_2016):
    """Eta squared of the 2016 counterparts of the targets: at least one q8c item, and the number ticked."""
    count = survey_2016.sustainability_items().sum(axis=1)
    return pd.DataFrame(
        {
            "country_share_2016": {
                "at least one of the four q8c items": country_share(count >= 1, survey_2016.country),
                "number of q8c items ticked (0-4)": country_share(count, survey_2016.country),
            }
        }
    )


def main():
    """Print and save the target tables (the 2016 check needs the 2016 survey file)."""
    survey = Survey()
    save(agreement(survey), "targets_agreement")
    save(country_share_table(survey), "targets_country_share")
    save(partial_pooling(survey), "targets_partial_pooling")
    survey_2016 = Survey2016(countries=sorted(set(survey.country)))
    print(f"2016: N = {len(survey_2016)}")
    save(country_share_2016(survey_2016), "targets_country_share_2016")


if __name__ == "__main__":
    main()
