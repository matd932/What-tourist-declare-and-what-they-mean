"""Dataset reading and cleaning: the sample, the predictors, the targets and the response style.

Step 1 of 10. Every other script reads the survey through this one.
    Before      nothing: this is the start.
    Question    which respondents and which variables enter the analysis, cleaned once, the same way
                for every script?
    Outcome     N = 25,595 respondents in 27 countries, 64 predictors, two targets (q5.4, S) and the
                response style; the rows match the baseline pipeline, so its frozen country folds apply.
    Next        eda.py looks at how these variables relate to each other.

Source: Flash Eurobarometer 499 (2021), GESIS ZA7807. The licensed files are not in git
(see ../data/README.md). Three inputs are needed:

    analysis/data/checkpoint_part1.pkl          the survey with all recoded variables
    data/processed/eb499_baseline.csv, folds.csv  baseline table and frozen fold map (`make data split`)
    data/raw/ZA7807.sav                          only for the group labels of the error analysis

Cleaning, in order:
    1. respondents without one of the six demographics or a country are dropped;
    2. respondents whose type of community (d13) is not coded 1-3 are dropped (N = 25,595);
    3. the rows are checked against the baseline table, in the same order, so the frozen fold map of the
       baseline pipeline applies row by row;
    4. codes that are not a point on a variable's scale ("don't know", refusals, "other") are listed in
       MISSING_CODES; each analysis says how it treats them (XGBoost keeps them as values, the linear
       model gives Q7 a "don't know" flag, the correlations set them to missing).

Response style: the number of the 43 boxes a respondent ticks outside Q5 (in Q1-Q4 and Q6). It measures
how much a person ticks in general, a way of answering, and it is not part of the targets.
Why it is built this way (literature):
    - a response style is a tendency to answer in a certain way regardless of the content of the
      question, and it adds systematic error (Van Vaerenbergh & Thomas, 2013, International Journal of
      Public Opinion Research 25(2), review of types, sources and remedies);
    - response styles differ between countries and bias correlations between scales (Baumgartner &
      Steenkamp, 2001, Journal of Marketing Research 38(2), 11 EU countries; Harzing, 2006,
      International Journal of Cross Cultural Management 6(2), 26 countries; van Herk, Poortinga &
      Verhallen, 2004, Journal of Cross-Cultural Psychology 35(3), six EU countries, where the styles
      also disagree with national statistics on actual behaviour), and appear in factual items too,
      varying with education and country development (He & van de Vijver, 2016, International Journal
      of Psychology 51(6));
    - a style is measured on items whose contents are unrelated, so that the person's true position on
      any one topic does not drive the score (Greenleaf, 1992, Public Opinion Quarterly 56(3)); the 43
      boxes come from five different questions and are barely correlated within countries (median
      |rho| 0.03, eda.py);
    - in "check all that apply" questions respondents tick fewer options than when asked yes/no for each,
      which suggests a weaker, satisficing way of answering (Rasinski, Mingay & Bradburn, 1994, Public
      Opinion Quarterly 58(3); Smyth, Dillman, Christian & Stern, 2006, Public Opinion Quarterly 70(1);
      satisficing: Krosnick, 1991, Applied Cognitive Psychology 5(3)); in a randomised experiment the
      gap was 8 points on average, while the order of the items stayed the same (Lau & Kennedy, 2019,
      Pew Research Center): how many boxes a person ticks reflects effort and habit as well as content,
      while which boxes they tick still carries the content;
    - controlling for a measured source of method variance is one of the statistical remedies reviewed by
      Podsakoff, MacKenzie, Lee & Podsakoff (2003, Journal of Applied Psychology 88(5)).

The 2016 survey (Flash Eurobarometer 432, GESIS ZA6654, analysis/data/ZA6654_v1-0-0.sav) is read by
Survey2016, for the checks in another year (eda.py, figures.py). Its sample: respondents who took a holiday
in 2015 (asked q8c), in the same 27 countries, with the six demographics, type of community 1-3 and a
household size (N = 16,970). Its sustainability items are the four q8c boxes; its response style counts
the boxes ticked in its other multiple-response questions (q5t, q6, q7t, q8b, q8d, q9: 42 boxes). The two
surveys have different respondents, so they are compared only at country level.

Run `python dataset.py` to print the cleaning log.
"""

import os
import pickle

import numpy as np
import pandas as pd

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(ANALYSIS_DIR)
RESULTS_DIR = os.path.join(ANALYSIS_DIR, "results")

# Six demographics: age, gender, education, occupation, type of community, household size.
DEMOGRAPHICS = ["d1", "d2", "d4r2", "d5", "d13", "d22"]

# The four sustainability criteria of Q4 are excluded: they ask almost the same thing as the target.
Q4_SUSTAINABILITY = [f"q4_total.{item}" for item in (6, 7, 8, 9)]

# The 64 admissible predictors (TR Section 3.2): demographics, travel before COVID (dx1), Q1 without
# 1.8 and 1.9 (too close to the target), Q2, Q3, Q4 without the sustainability criteria, Q6, Q7.
# The regional tourism-pressure index (wTPI) is not among them: it works as a label of the country.
PREDICTORS = (
    DEMOGRAPHICS
    + ["dx1"]
    + [f"q1.{item}" for item in range(1, 13) if item not in (8, 9)]
    + [f"q2.{item}" for item in range(1, 10)]
    + [f"q3.{item}" for item in range(1, 11)]
    + [f"q4_total.{item}" for item in range(1, 13) if f"q4_total.{item}" not in Q4_SUSTAINABILITY]
    + [f"q6.{item}" for item in range(1, 13)]
    + [f"q7_{item}" for item in range(1, 9)]
)

# The 43 tick boxes outside Q5 counted by the response style, in Q1-Q4 and Q6 (TR Section 4.2).
RESPONSE_STYLE_ITEMS = (
    [f"q1.{item}" for item in (1, 2, 3, 4, 5, 6, 7, 11)]
    + [f"q2.{item}" for item in range(1, 9)]
    + [f"q3.{item}" for item in range(1, 10)]
    + [f"q4_total.{item}" for item in (1, 2, 3, 4, 5, 10, 11)]
    + [f"q6.{item}" for item in range(1, 12)]
)

# The nine options of Q5, "Are you prepared to change your travel habits to be more sustainable?"
Q5_ITEMS = [f"q5.{item}" for item in range(1, 10)]

# Encoding of the linear model: categories as dummies, Q7 ratings with a "don't know" flag.
CATEGORICAL = ["d2", "d4r2", "d5", "d13", "dx1"]
Q7_ITEMS = [f"q7_{item}" for item in range(1, 9)]
DONT_KNOW = 998

# The 2016 survey: sustainability items and the boxes of its response style.
Q8C_ITEMS_2016 = [f"q8c.{item}" for item in range(1, 5)]
RESPONSE_STYLE_ITEMS_2016 = (
    [f"q5t.{item}" for item in range(1, 9)]
    + [f"q6.{item}" for item in range(1, 8)]
    + [f"q7t.{item}" for item in range(1, 8)]
    + [f"q8b.{item}" for item in range(1, 7)]
    + [f"q8d.{item}" for item in range(1, 7)]
    + [f"q9.{item}" for item in range(1, 9)]
)

# Codes that are not a point on the variable's scale; every other value is a real answer.
MISSING_CODES = {
    "d2": (3,),  # gender: "other / none of these" has no place between 1 and 2
    "d4r2": (996, 997, 998, 999),  # education: still studying, never, don't know, refusal
    "d5": (999,),  # occupation: refusal
    "d22": (98, 99),  # household size: don't know, refusal
    "dx1": (998,),  # travel before COVID: don't know
    **{item: (DONT_KNOW,) for item in Q7_ITEMS},  # Q7 ratings: don't know
}


class Survey:
    """The analysis sample of Flash Eurobarometer 499, aligned with the frozen fold map.

    Attributes
    ----------
    frame : pandas.DataFrame
        One row per respondent (N = 25,595), with every recoded survey variable.
    fold : numpy.ndarray
        The frozen country-to-fold map of the baseline pipeline (10 folds of whole countries).
    country : numpy.ndarray
        Two-letter country code (isocntry; Germany is one code, DE), used for the fold maps and every
        country statistic. 27 countries.
    cleaning_log : pandas.DataFrame
        Respondents kept after each cleaning step.
    """

    def __init__(self, analysis_dir=ANALYSIS_DIR, repo_dir=REPO_DIR):
        with open(os.path.join(analysis_dir, "data", "checkpoint_part1.pkl"), "rb") as handle:
            survey = pickle.load(handle)["eurobarometro"]
        complete = survey.dropna(subset=DEMOGRAPHICS + ["isocntry"])
        frame = complete[complete["d13"].isin([1, 2, 3])].reset_index(drop=True).copy()
        frame["S"] = frame[Q5_ITEMS].astype(float).sum(axis=1)
        self.cleaning_log = pd.DataFrame(
            {
                "step": ["all respondents", "with demographics and country", "type of community coded 1-3"],
                "respondents": [len(survey), len(complete), len(frame)],
            }
        )

        table = pd.read_csv(os.path.join(repo_dir, "data", "processed", "eb499_baseline.csv"))
        folds = pd.read_csv(os.path.join(repo_dir, "data", "processed", "folds.csv"))
        assert (table.respondent_id.values == folds.respondent_id.values).all(), "fold map not aligned"
        assert len(table) == len(frame), "sample size differs from the baseline table"
        assert (frame["q5.4"].astype(int).values == table["y"].values).all(), "rows differ from the baseline"
        assert (frame["isocntry"].values == table["country"].values).all(), "countries differ"

        self.repo_dir = repo_dir
        self.frame = frame
        self.fold = folds.fold.values
        self.country = frame["isocntry"].values
        assert len(np.unique(self.country)) == 27, "27 countries, one code each"

    def __len__(self):
        return len(self.frame)

    # ------------------------------------------------------------------ targets
    @property
    def targets(self):
        """The two targets (see targets.py).

        q5.4   willing to travel to less visited destinations (yes/no, 39.6% yes)
        S      number of Q5 options ticked (0-9)
        """
        return {"q5.4": self.frame["q5.4"].astype(int).values, "S": self.frame["S"].values}

    @staticmethod
    def is_count(target):
        """True for the count target S (regression), False for q5.4 (classification)."""
        return target == "S"

    # ------------------------------------------------------------------ predictors
    def predictors(self):
        """The 64 predictors as numbers, codes kept as they are (XGBoost splits on them)."""
        return self.frame[PREDICTORS].astype(float).values

    def clean_values(self, names=PREDICTORS):
        """The given columns as numbers, with the codes of MISSING_CODES set to missing (NaN)."""
        values = self.frame[list(names)].astype(float)
        for name, codes in MISSING_CODES.items():
            if name in values:
                values[name] = values[name].mask(values[name].isin(codes))
        return values

    def demographics(self):
        """Design matrix of the six demographics for the linear baseline.

        Age (d1) and household size (d22) as numbers, d22 codes 98/99 set to 0 with a 0/1 'missing' column;
        gender, education, occupation and type of community as dummies, first category dropped.
        """
        dem = self.frame[DEMOGRAPHICS].astype(float).copy()
        missing = (dem["d22"] >= 98).astype(float)
        dem.loc[missing == 1, "d22"] = 0.0
        design = pd.concat(
            [
                dem[["d1", "d22"]],
                missing.rename("d22_missing"),
                pd.get_dummies(dem[["d2", "d4r2", "d5", "d13"]].astype(int).astype(str), drop_first=True),
            ],
            axis=1,
        ).astype(float)
        assert not design.isna().any().any()
        return design.values

    def response_style(self, leave_out=()):
        """Number of the 43 boxes outside Q5 that a respondent ticks (missing counted as not ticked).

        leave_out removes boxes from the count, e.g. ("q6.2",) when q6.2 itself is tested, so that it is
        not counted twice.
        """
        items = [item for item in RESPONSE_STYLE_ITEMS if item not in leave_out]
        return self.frame[items].astype(float).fillna(0).sum(axis=1).values

    def demographics_and_response_style(self, leave_out=()):
        """The reference model of the TR: six demographics plus the response style."""
        return np.column_stack([self.demographics(), self.response_style(leave_out)])

    def linear_design(self, train):
        """The 64 predictors encoded for the linear model.

        Categories (gender, education, occupation, community, travel before COVID) as dummies; the other
        boxes as 0/1 numbers; each Q7 rating with a 'don't know' flag and the missing rating replaced by
        its mean on the training rows only (train), so no information comes from the test countries.
        """
        parts = [
            pd.get_dummies(self.frame[var].astype(int).astype(str), prefix=var, drop_first=True).astype(float)
            for var in CATEGORICAL
        ]
        rest = [var for var in PREDICTORS if var not in CATEGORICAL + Q7_ITEMS]
        parts.append(self.frame[rest].astype(float))
        for var in Q7_ITEMS:
            answers = self.frame[var].astype(float)
            dont_know = (answers == DONT_KNOW).astype(float)
            answers = answers.where(answers != DONT_KNOW)
            parts.append(
                pd.DataFrame({var: answers.fillna(answers.iloc[train].mean()), var + "_DK": dont_know})
            )
        return pd.concat(parts, axis=1).values

    def columns(self, names):
        """Any survey columns as numbers (NaN kept)."""
        return self.frame[list(names)].astype(float).values

    # ------------------------------------------------------------------ groups for the error analysis
    def group_labels(self):
        """Demographic group of each respondent, for the error analysis (TR Section 4.4).

        Age bands (d1r2), occupation in four classes (d5r) and nationality (d3c) come from the raw file
        data/raw/ZA7807.sav, matched on the respondent id.
        """
        import pyreadstat

        raw, _ = pyreadstat.read_sav(
            os.path.join(self.repo_dir, "data", "raw", "ZA7807.sav"), usecols=["uniqid", "d1r2", "d5r", "d3c"]
        )
        frame = self.frame.drop(columns=[c for c in ["d1r2", "d5r", "d3c"] if c in self.frame.columns])
        frame = frame.merge(raw, on="uniqid", how="left", validate="one_to_one")
        assert len(frame) == len(self) and frame[["d1r2", "d5r", "d3c"]].notna().all().all()
        return {
            "gender": frame["d2"].map({1: "male", 2: "female"}).fillna("other").values,
            "age": frame["d1r2"]
            .map({1: "15-24", 2: "25-34", 3: "35-44", 4: "45-54", 5: "55-64", 6: "65+"})
            .values,
            "education": frame["d4r2"]
            .map({1: "up to 15", 2: "16-19", 3: "20+", 996: "still studying", 997: "never"})
            .fillna("unknown")
            .values,
            "occupation": frame["d5r"]
            .map({1: "self-employed", 2: "employee", 3: "manual worker", 4: "without professional activity"})
            .fillna("refusal")
            .values,
            "community": frame["d13"].map({1: "rural", 2: "small/middle town", 3: "large town"}).values,
            "nationality": np.where(frame["d3c"] == 9, "national", "non-national"),
        }


class Survey2016:
    """The 2016 sample of Flash Eurobarometer 432 (N = 16,970), for checks in another year.

    Attributes
    ----------
    frame : pandas.DataFrame
        One row per respondent who took a holiday in 2015, in the 27 countries of the 2021 sample.
    country : numpy.ndarray
        Two-letter country code.

    Parameters
    ----------
    countries : list of str, optional
        Keep only these countries (the 27 of the 2021 sample).
    complete_demographics : bool
        True (default): only respondents with the six demographics (N = 16,970), as in the analyses.
        False: every respondent asked q8c (N = 19,833 in the 27 countries), as for the country positions
        of figure 5 in the TR.
    """

    def __init__(self, analysis_dir=ANALYSIS_DIR, countries=None, complete_demographics=True):
        import pyreadstat

        frame, _ = pyreadstat.read_sav(os.path.join(analysis_dir, "data", "ZA6654_v1-0-0.sav"))
        frame["iso"] = frame["isocntry"].str[:2]
        frame = frame[frame["q8c.1"].notna()]  # asked q8c: took a holiday in 2015
        if countries is not None:
            frame = frame[frame["iso"].isin(countries)]
        if complete_demographics:
            frame = frame.dropna(subset=DEMOGRAPHICS)
            frame = frame[frame["d13"].isin([1, 2, 3]) & (frame["d22"] < 98)]
        self.frame = frame.reset_index(drop=True)
        self.country = frame["iso"].values

    def __len__(self):
        return len(self.frame)

    def sustainability_items(self):
        """The four q8c boxes as a 0/1 matrix (not ticked when missing)."""
        return self.frame[Q8C_ITEMS_2016].astype(float).fillna(0).astype(int).values

    def response_style(self):
        """Number of the 42 boxes ticked in the other multiple-response questions of 2016."""
        return self.frame[RESPONSE_STYLE_ITEMS_2016].astype(float).fillna(0).sum(axis=1).values


def save(table, name):
    """Print a table and write it to results/<name>.csv."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    table.to_csv(os.path.join(RESULTS_DIR, name + ".csv"), index=not isinstance(table.index, pd.RangeIndex))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\n== {name}\n{table.round(4).to_string()}", flush=True)


def main():
    """Print and save the cleaning log and the size of the sample."""
    survey = Survey()
    save(survey.cleaning_log, "dataset_cleaning_log")
    missing = {
        name: int(survey.frame[name].astype(float).isin(codes).sum()) for name, codes in MISSING_CODES.items()
    }
    save(pd.Series(missing, name="respondents_with_code").to_frame(), "dataset_codes_outside_the_scale")
    print(
        f"\nN = {len(survey)}, countries = {len(np.unique(survey.country))}, "
        f"predictors = {len(PREDICTORS)}, response-style boxes = {len(RESPONSE_STYLE_ITEMS)}"
    )


if __name__ == "__main__":
    main()
