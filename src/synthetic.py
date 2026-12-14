"""Generate a synthetic stand-in for the Eurobarometer 499 file (clean-env check).

The real microdata (GESIS ZA7807) may not be redistributed, so this module writes
a file with the same variable names, codes and format that `src/data.py` reads:

  uniqid    respondent id
  isocntry  the 27 country codes of config.COUNTRY_FOLDS
  q5.4      target, 0/1
  d1        age, 15-90
  d4        age when full-time education ended, 14-30 (some missing)
  d5        occupation code, 1-18
  d13       community type 1-3, plus some 8 ("don't know") rows to be dropped

All distributions are INVENTED here, not estimated from the survey: nothing of
the real respondents is in this file. The target follows a known logistic
model (a random country intercept plus a small negative age effect), so the
pipeline output can be checked against a known truth. Results on this file say
nothing about the thesis question; they only show that the code runs end to end.

Run: python -m src.synthetic   (or `make synthetic`, which also runs the 5 stages)
"""

import numpy as np
import pandas as pd

from src import config
from src.logs import get_logger

N_PER_COUNTRY = 200
AGE_EFFECT = -0.02          # log-odds per year of age (known truth)
COUNTRY_SD = 0.6            # SD of the country intercepts (known truth)


def generate(seed: int = config.SEED) -> pd.DataFrame:
    """Invented respondents with the ZA7807 columns and codes.

    Country intercepts and the age effect are known (COUNTRY_SD, AGE_EFFECT).
    """
    rng = np.random.default_rng(seed)
    countries = sorted(config.COUNTRY_FOLDS)
    intercept = dict(zip(countries, rng.normal(-0.4, COUNTRY_SD, len(countries))))

    n = N_PER_COUNTRY * len(countries)
    df = pd.DataFrame({
        "uniqid": np.arange(1, n + 1, dtype=float),
        "isocntry": np.repeat(countries, N_PER_COUNTRY),
        "d1": rng.integers(15, 91, n).astype(float),
        "d4": rng.integers(14, 31, n).astype(float),
        "d5": rng.integers(1, 19, n).astype(float),
        "d13": rng.choice([1.0, 2.0, 3.0, 8.0], n, p=[0.30, 0.34, 0.34, 0.02]),
    })
    logit = df["isocntry"].map(intercept) + AGE_EFFECT * (df["d1"] - 50)
    df["q5.4"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    # a few missing answers so that the cleaning step is exercised
    df.loc[rng.random(n) < 0.01, "d4"] = np.nan
    return df[["uniqid", "isocntry", "q5.4", "d1", "d4", "d5", "d13"]]


def main() -> None:
    """Write the synthetic SPSS file to config.SYNTHETIC_SAV."""
    import pyreadstat

    df = generate()
    config.SYNTHETIC_SAV.parent.mkdir(parents=True, exist_ok=True)
    pyreadstat.write_sav(df, str(config.SYNTHETIC_SAV))
    get_logger("synthetic").info(
        "%d generated respondents (invented distributions), %d countries, "
        "%.1f%% positive -> %s", len(df), df["isocntry"].nunique(),
        100 * df["q5.4"].mean(), config.SYNTHETIC_SAV)


if __name__ == "__main__":
    main()
