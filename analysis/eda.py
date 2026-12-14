"""Exploratory data analysis: how the variables relate to each other and to the response style.

Step 2 of 10.
    Before      dataset.py fixed the sample and the variables.
    Question    before any model: do the predictors repeat each other, and how does the habit of
                ticking boxes (the response style) run through the answers, between countries, within
                them and across years?
    Outcome     the predictors barely overlap (no pair above |rho| 0.5 within countries). The response
                style goes with S between countries (rho 0.84) and within them (r 0.42), but its country
                order is not stable from 2016 to 2021 (rho 0.05). With the response style removed, one
                common factor still holds half of the nine Q5 options (50%; 48% for q8c in 2016): S is
                more than a count of ticks.
    Next        descriptive.py describes the sample and checks the response style is a reliable count.

Four questions:

1. Do the predictors carry the same information? If many pairs were strongly correlated, the importance
   ranking (TR Section 3.6) would be unstable, because a model can use either of two twin predictors, and
   the coefficients of the linear model could not be read one by one (multicollinearity). After the TR.
2. What shape does the response style have against the targets? (mean S and share willing by number of
   boxes ticked; the straight line is tested in evaluation.py, linearity_check). After the TR.
3. Do the nine Q5 options share one content, or only the habit of ticking? Factor structure of their
   tetrachoric correlations (TR Section 3.7, A2), in 2021 and, as a check in another year, for the four
   sustainability items q8c of the 2016 survey. Four rows per year:
       (A) pooled, Pearson         the correlations of 0/1 answers as they are
       (A) pooled, tetrachoric     the correlations of the latent tendencies behind the answers
       (B) within countries        tetrachoric matrix of each country, averaged by sample size, so the
                                   differences between countries cannot create the common factor
       (C) (B), response style removed   partial correlations given each item's biserial correlation
                                   with the response style
   Reported: first and second eigenvalue, share of the first (eigenvalue / number of items), KMO.
   TR: 2021 first eigenvalue 5.00 of 9 within countries (56%), 4.51 (50%) with the response style
   removed, KMO 0.915; 2016 48% with the response style removed (the TR writes 1.91 of 4; the value
   is 1.905, so 1.90 of 4 when rounded).
   Added after the TR: the loading of each Q5 option on the first factor of the within-country matrix
   (B), eigenvector times the square root of the first eigenvalue: 0.67 to 0.80, q5.4 0.71. Every
   option loads about equally, so q5.4 alone is one ninth of a common tendency.
4. Does the response style go with the targets between countries and within them, and is it stable
   across years? (TR Sections 3.7, 4.3; figure 5)
       Spearman rho of the 27 country means: response style vs S and vs q5.4 (TR: 0.84), response style
       2016 vs 2021 (TR: 0.05, p = 0.81), with a permutation p (10,000 shuffles, seed 42);
       within-country Pearson r between response style and each target (TR: 0.42 for S).
   Why it matters: raw country means can mix real differences with differences in how people use the
   answer format, so cross-country comparisons need equivalent measurement (Davidov, Meuleman,
   Cieciuch, Schmidt & Billiet, 2014, Annual Review of Sociology 40) and should be checked for
   differences in scale usage (Ulitzsch, Henninger & Meiser, 2024, Scientific Reports 14).

Tetrachoric correlation: for two yes/no answers, the correlation of two normal latent tendencies that, cut
at thresholds, would give the observed 2x2 table. Pearson correlations of 0/1 answers are smaller when the
shares of "yes" differ, so they understate the association. The tetrachoric is the two-category case of
the polychoric correlation (Olsson, 1979, Psychometrika 44(4)). KMO, the Kaiser-Meyer-Olkin measure of
sampling adequacy, comes from Kaiser (1970, Psychometrika 35(4)) as revised by Kaiser & Rice (1974,
Educational and Psychological Measurement 34(1)); values in the 0.90s are usually labelled
"marvelous" (a label attributed to Kaiser, not checked in the original text).

Choices for the correlations:
    Spearman (rank) correlation   most predictors are yes/no boxes or ordered answers, not measurements;
                                  Spearman needs only an order and is not driven by extreme values.
    within countries              each predictor is ranked inside its country and centred on the country
                                  mean rank before correlating, so a correlation cannot come from countries
                                  that answer everything more (the same logic as the out-of-country design).
                                  This is centring within cluster, which isolates the within-cluster
                                  relation from the between-cluster one (Enders & Tofighi, 2007,
                                  Psychological Methods 12(2)). The pooled correlation is kept for
                                  comparison.
    codes outside the scale       set to missing (dataset.MISSING_CODES); correlations use the respondents
                                  who answered both questions (pairwise).
    occupation (d5)               its 21 codes have no order, so it is left out of the rank correlations
                                  (63 ordered predictors, 1,953 pairs). Its link with every other variable
                                  is the correlation ratio eta: the square root of the share of the
                                  variable's within-country variance that lies between occupations (0-1).
    variance inflation factor     VIF_j = 1 / (1 - R2_j), R2_j from regressing predictor j on the other 62;
                                  read from the diagonal of the inverse correlation matrix. Common rules of
                                  thumb call VIF above 5 or 10 a problem; O'Brien (2007, Quality &
                                  Quantity 41) warns these thresholds are not to be applied mechanically.
                                  Here the largest VIF is 1.45, far from either.
    the 43 boxes of the response style   the same within-country rho, restricted to the pairs where both
                                  predictors are boxes of the response style (43 x 42 / 2 = 903 pairs):
                                  median |rho| 0.03, mean rho 0.01. The 735 pairs of boxes from different
                                  questions are the ones that match the correlation of the five counts:
                                  median rho 0.02, two in three positive (inside one question the boxes
                                  compete: median rho -0.05). The boxes share almost no content, yet their
                                  five counts correlate 0.27 (descriptive.py): what they share is how many
                                  boxes a person ticks. After the TR.

Run `python eda.py` (about 3 minutes; the 2016 survey file is needed for questions 3 and 4).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm, spearmanr

from dataset import PREDICTORS, Q5_ITEMS, RESPONSE_STYLE_ITEMS, Survey, Survey2016, save
from descriptive import country_share

NOT_ORDERED = "d5"
ORDERED = [name for name in PREDICTORS if name != NOT_ORDERED]

# The question (block) each predictor belongs to, for PredictorCorrelations.by_question().
QUESTION_OF = {
    **{name: "demographics" for name in ["d1", "d2", "d4r2", "d5", "d13", "d22"]},
    "dx1": "travel before COVID",
    **{
        name: name.split(".")[0].upper()
        for name in PREDICTORS
        if name.startswith(("q1.", "q2.", "q3.", "q6."))
    },
    **{name: "Q4" for name in PREDICTORS if name.startswith("q4_total.")},
    **{name: "Q7" for name in PREDICTORS if name.startswith("q7_")},
}
assert set(QUESTION_OF) == set(PREDICTORS), "every predictor needs a question"

# Bands of the response style for the shape table (boxes ticked outside Q5).
STYLE_BANDS = [0, 3, 5, 7, 9, 11, 13, 15, 18, 21, 44]


def _centred_ranks(values, country):
    """Rank each column inside its country, then subtract the country's mean rank."""
    ranks = values.groupby(country).rank()
    return ranks - ranks.groupby(country).transform("mean")


def _correlation_ratio(values, groups):
    """Eta: square root of the share of the variance of values that lies between groups (0-1).

    The same eta squared as descriptive.country_share, on the respondents with both values.
    """
    keep = (values.notna() & groups.notna()).values
    return float(np.sqrt(country_share(values.values[keep], groups.values[keep])))


class PredictorCorrelations:
    """Spearman correlations of the 63 ordered predictors, pooled and within countries.

    Parameters
    ----------
    survey : dataset.Survey
    """

    def __init__(self, survey):
        self.values = survey.clean_values()
        self.country = survey.country
        self.survey = survey
        self.ranks = _centred_ranks(self.values[ORDERED], self.country)
        self.within = self.ranks.corr()
        self.pooled = self.values[ORDERED].rank().corr()

    def _centred(self, name, values):
        """Within-country centred ranks of one extra variable (response style or a target)."""
        return _centred_ranks(pd.DataFrame({name: np.asarray(values, float)}), self.country)[name]

    def pairs(self):
        """One row per pair of ordered predictors (63 x 62 / 2 = 1,953): pooled and within-country rho."""
        upper = np.triu(np.ones(self.within.shape, dtype=bool), k=1)
        rows, cols = np.where(upper)
        names = np.array(ORDERED)
        return pd.DataFrame(
            {
                "first": names[rows],
                "second": names[cols],
                "question_first": [QUESTION_OF[n] for n in names[rows]],
                "question_second": [QUESTION_OF[n] for n in names[cols]],
                "pooled": self.pooled.values[upper],
                "within_countries": self.within.values[upper],
            }
        )

    def summary(self):
        """Distribution of |rho| over all pairs: median, share above 0.3 and 0.5, maximum."""
        pairs = self.pairs()
        out = {}
        for column in ["pooled", "within_countries"]:
            absolute = pairs[column].abs()
            out[column] = {
                "pairs": len(absolute),
                "median_abs_rho": absolute.median(),
                "share_abs_rho_0.3_or_more": (absolute >= 0.3).mean(),
                "share_abs_rho_0.5_or_more": (absolute >= 0.5).mean(),
                "max_abs_rho": absolute.max(),
            }
        return pd.DataFrame(out)

    def response_style_boxes(self):
        """Spearman rho within countries between the 43 response-style boxes.

        All 903 pairs, the pairs inside one question, and the pairs across different questions (these match
        the correlation of the five counts).
        """
        pairs = self.pairs()
        boxes = pairs[pairs["first"].isin(RESPONSE_STYLE_ITEMS) & pairs["second"].isin(RESPONSE_STYLE_ITEMS)]
        same = boxes.question_first == boxes.question_second
        columns = {}
        for name, rho in [
            ("all pairs", boxes.within_countries),
            ("same question", boxes.within_countries[same]),
            ("different questions", boxes.within_countries[~same]),
        ]:
            columns[name] = {
                "pairs": len(rho),
                "median_rho": rho.median(),
                "median_abs_rho": rho.abs().median(),
                "mean_rho": rho.mean(),
                "share_positive": (rho > 0).mean(),
                "share_abs_rho_0.3_or_more": (rho.abs() >= 0.3).mean(),
            }
        return pd.DataFrame(columns)

    def strong_pairs(self, threshold=0.5):
        """Pairs with |rho| >= threshold within countries, strongest first."""
        pairs = self.pairs()
        strong = pairs[pairs.within_countries.abs() >= threshold]
        return strong.sort_values("within_countries", key=abs, ascending=False).reset_index(drop=True)

    def by_question(self):
        """Mean |rho| within countries, for pairs inside the same question and pairs across questions."""
        pairs = self.pairs()
        same = pairs.question_first == pairs.question_second
        inside = pairs[same].groupby("question_first").within_countries.apply(lambda r: r.abs().mean())
        table = inside.rename("mean_abs_rho_inside_question").to_frame()
        table["pairs_inside_question"] = pairs[same].groupby("question_first").size()
        table.loc["across questions"] = [pairs[~same].within_countries.abs().mean(), int((~same).sum())]
        return table.sort_values("mean_abs_rho_inside_question", ascending=False)

    def with_response_style(self):
        """Within-country rho of each ordered predictor with the response style (43 boxes outside Q5)."""
        style = self._centred("response_style", self.survey.response_style())
        return (
            self.ranks.corrwith(style)
            .rename("rho_with_response_style")
            .sort_values(ascending=False)
            .to_frame()
        )

    def with_targets(self):
        """Within-country rho of each ordered predictor with q5.4 and with S."""
        columns = {
            f"rho_with_{target}": self.ranks.corrwith(self._centred(target, y))
            for target, y in self.survey.targets.items()
        }
        return pd.DataFrame(columns).sort_values("rho_with_S", ascending=False)

    def vif(self):
        """Variance inflation factor of each ordered predictor, from the within-country correlation matrix.

        The pairwise matrix is first made positive definite (eigenvalues below 1e-6 raised), because
        pairwise deletion can give a matrix that is not exactly positive definite.
        """
        eigenvalues, vectors = np.linalg.eigh(self.within.values)
        repaired = vectors @ np.diag(np.clip(eigenvalues, 1e-6, None)) @ vectors.T
        scale = np.sqrt(np.diag(repaired))
        repaired = repaired / np.outer(scale, scale)
        factors = np.diag(np.linalg.inv(repaired))
        return pd.DataFrame({"vif": factors}, index=ORDERED).sort_values("vif", ascending=False)

    def occupation(self):
        """Eta of every ordered predictor, the response style and the targets across the occupations (d5).

        Computed on within-country centred ranks, so occupations are compared inside countries.
        """
        groups = self.values[NOT_ORDERED]
        columns = dict(self.ranks.items())
        columns["response_style"] = self._centred("response_style", self.survey.response_style())
        for target, y in self.survey.targets.items():
            columns[target] = self._centred(target, y)
        eta = {name: _correlation_ratio(column, groups) for name, column in columns.items()}
        return pd.Series(eta, name="eta_across_occupations").sort_values(ascending=False).to_frame()


def response_style_shape(survey):
    """Respondents, mean S and share willing (q5.4) by band of the response style."""
    style = survey.response_style()
    labels = [f"{low}-{high - 1}" for low, high in zip(STYLE_BANDS[:-1], STYLE_BANDS[1:], strict=True)]
    band = pd.cut(style, STYLE_BANDS, right=False, labels=labels)
    frame = pd.DataFrame({"band": band, "S": survey.targets["S"], "q5.4": survey.targets["q5.4"]})
    return frame.groupby("band", observed=True).agg(
        respondents=("S", "size"), mean_S=("S", "mean"), share_willing_q54=("q5.4", "mean")
    )


# ------------------------------------------------------------------ 3. tetrachoric factor structure
def tetrachoric(x, y):
    """Tetrachoric correlation of two 0/1 vectors (0.5 added to each cell to avoid empty cells)."""
    a = ((x == 1) & (y == 1)).sum() + 0.5
    b = ((x == 1) & (y == 0)).sum() + 0.5
    c = ((x == 0) & (y == 1)).sum() + 0.5
    d = ((x == 0) & (y == 0)).sum() + 0.5
    n = a + b + c + d
    threshold_x, threshold_y, both_yes = norm.ppf((c + d) / n), norm.ppf((b + d) / n), a / n

    def gap(rho):  # model probability that both latent tendencies pass their threshold, minus observed
        joint = multivariate_normal.cdf([threshold_x, threshold_y], cov=[[1, rho], [rho, 1]])
        return 1 - norm.cdf(threshold_x) - norm.cdf(threshold_y) + joint - both_yes

    return brentq(gap, -0.999, 0.999)


def tetrachoric_matrix(boxes):
    """Matrix of tetrachoric correlations between the columns of a 0/1 matrix."""
    k = boxes.shape[1]
    corr = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            corr[i, j] = corr[j, i] = tetrachoric(boxes[:, i], boxes[:, j])
    return corr


def _biserial(item, style):
    """Correlation of a 0/1 item's latent tendency with the response style (biserial)."""
    share = item.mean()
    if share in (0, 1):
        return 0.0
    point_biserial = np.corrcoef(item, style)[0, 1]
    return float(
        np.clip(point_biserial * np.sqrt(share * (1 - share)) / norm.pdf(norm.ppf(share)), -0.99, 0.99)
    )


def _remove(corr, with_style):
    """Partial correlation matrix, given each item's correlation with the response style."""
    partial = corr - np.outer(with_style, with_style)
    sd = np.sqrt(np.clip(np.diag(partial), 1e-9, None))
    return partial / np.outer(sd, sd)


def kmo(corr):
    """Kaiser-Meyer-Olkin measure: above 0.8, the items are well suited to a factor analysis."""
    inverse = np.linalg.inv(corr)
    partial = -inverse / np.sqrt(np.outer(np.diag(inverse), np.diag(inverse)))
    off = ~np.eye(len(corr), dtype=bool)
    return (corr[off] ** 2).sum() / ((corr[off] ** 2).sum() + (partial[off] ** 2).sum())


def factor_summary(corr):
    """Eigenvalues, share of the first, KMO, positive definiteness and mean correlation of a matrix."""
    eigenvalues = np.sort(np.linalg.eigvalsh(corr))[::-1]
    return dict(
        first_eigenvalue=eigenvalues[0],
        second_eigenvalue=eigenvalues[1],
        share_first=eigenvalues[0] / len(corr),
        kmo=kmo(corr),
        positive_definite=bool(eigenvalues[-1] > 0),
        mean_correlation=corr[~np.eye(len(corr), dtype=bool)].mean(),
    )


def tetrachoric_analysis(items, style, country):
    """The four rows (A) Pearson, (A) tetrachoric, (B) within countries, (C) (B) net of the response style.

    Parameters
    ----------
    items : numpy.ndarray
        0/1 matrix, one column per item.
    style : numpy.ndarray
        Response style of each respondent (boxes ticked outside the items).
    country : numpy.ndarray
        Country of each respondent.
    """
    rows = [
        dict(correlation="Pearson", part="(A) pooled", **factor_summary(np.corrcoef(items.T))),
        dict(correlation="tetrachoric", part="(A) pooled", **factor_summary(tetrachoric_matrix(items))),
    ]
    within, net, weight = 0, 0, 0
    for c in np.unique(country):
        inside = country == c
        corr = tetrachoric_matrix(items[inside])
        with_style = np.array([_biserial(items[inside, i], style[inside]) for i in range(items.shape[1])])
        within = within + inside.sum() * corr
        net = net + inside.sum() * _remove(corr, with_style)
        weight += inside.sum()
    rows.append(
        dict(correlation="tetrachoric", part="(B) within countries", **factor_summary(within / weight))
    )
    rows.append(
        dict(
            correlation="tetrachoric",
            part="(C) within countries, response style removed",
            **factor_summary(net / weight),
        )
    )
    return pd.DataFrame(rows)


def q5_loadings(survey):
    """Loading of each Q5 option on the first factor of the within-country tetrachoric matrix (row B).

    The matrix of each country is averaged by sample size, as in tetrachoric_analysis; the loading is the
    first eigenvector times the square root of its eigenvalue, signed so that the loadings are positive.
    """
    items, country = survey.frame[Q5_ITEMS].astype(int).values, survey.country
    within = sum((country == c).sum() * tetrachoric_matrix(items[country == c]) for c in np.unique(country))
    eigenvalues, vectors = np.linalg.eigh(within / len(country))
    first = vectors[:, -1] * np.sqrt(eigenvalues[-1])
    return pd.DataFrame({"loading_first_factor": first * np.sign(first.sum())}, index=Q5_ITEMS)


def tetrachoric_both_years(survey, survey_2016):
    """Tetrachoric analysis of the nine Q5 options (2021) and of the four q8c items (2016)."""
    year_2021 = tetrachoric_analysis(
        survey.frame[Q5_ITEMS].astype(int).values, survey.response_style(), survey.country
    )
    year_2016 = tetrachoric_analysis(
        survey_2016.sustainability_items(), survey_2016.response_style(), survey_2016.country
    )
    year_2021.insert(0, "items", "2021: nine Q5 options")
    year_2016.insert(0, "items", "2016: four q8c items")
    return pd.concat([year_2021, year_2016], ignore_index=True)


# ------------------------------------------------------------------ 4. response style and countries
def _permutation_rho(x, y, rng, shuffles=10_000):
    """Spearman rho and its two-sided permutation p (share of shuffles with |rho| at least as large)."""
    rho = spearmanr(x, y).statistic
    null = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(shuffles)])
    return rho, float((np.abs(null) >= abs(rho)).mean())


def _within(values, country):
    """Values minus their country mean."""
    values = np.asarray(values, float)
    return values - pd.Series(values).groupby(country).transform("mean").values


def country_level(survey, survey_2016_all):
    """Country means and the correlations of question 4.

    survey_2016_all holds every 2016 respondent asked q8c (no demographics filter), as in figure 5.
    """
    style = survey.response_style()
    means = (
        pd.DataFrame({"style_2021": style, "q5.4": survey.targets["q5.4"], "S": survey.targets["S"]})
        .groupby(survey.country)
        .mean()
    )
    style_2016 = pd.Series(survey_2016_all.response_style()).groupby(survey_2016_all.country).mean()
    means = means.join(style_2016.rename("style_2016"), how="inner")
    assert len(means) == 27, "the 27 countries of both surveys"

    rng = np.random.default_rng(42)
    rows = []
    for first, second, label in [
        ("style_2021", "S", "country means: response style vs S"),
        ("style_2021", "q5.4", "country means: response style vs q5.4"),
        ("style_2016", "style_2021", "country means: response style 2016 vs 2021"),
    ]:
        rho, p = _permutation_rho(means[first].values, means[second].values, rng)
        rows.append(dict(test=label, statistic="Spearman rho (27 countries)", value=rho, permutation_p=p))
    for target, y in survey.targets.items():
        r = np.corrcoef(_within(style, survey.country), _within(y, survey.country))[0, 1]
        rows.append(
            dict(
                test=f"people within countries: response style vs {target}",
                statistic="Pearson r",
                value=r,
                permutation_p=np.nan,
            )
        )
    return means, pd.DataFrame(rows)


def main():
    """Print and save the correlation tables, the shape of the response style, the tetrachoric factor
    structure and the country-level correlations.
    """
    survey = Survey()
    countries = sorted(set(survey.country))
    survey_2016 = Survey2016(countries=countries)
    survey_2016_all = Survey2016(countries=countries, complete_demographics=False)
    means, tests = country_level(survey, survey_2016_all)
    save(means, "eda_country_means")
    save(tests, "eda_country_level")
    save(tetrachoric_both_years(survey, survey_2016), "eda_tetrachoric_factor")
    save(q5_loadings(survey), "eda_q5_loadings")
    correlations = PredictorCorrelations(survey)
    save(correlations.summary(), "eda_correlations_summary")
    save(correlations.response_style_boxes(), "eda_correlations_response_style_boxes")
    save(correlations.strong_pairs(), "eda_correlations_strong_pairs")
    save(correlations.by_question(), "eda_correlations_by_question")
    save(correlations.with_response_style(), "eda_correlations_with_response_style")
    save(correlations.with_targets(), "eda_correlations_with_targets")
    save(correlations.vif(), "eda_vif")
    save(correlations.occupation(), "eda_occupation_eta")
    save(correlations.pairs(), "eda_correlations_all_pairs")
    save(response_style_shape(survey), "eda_response_style_shape")


if __name__ == "__main__":
    main()
