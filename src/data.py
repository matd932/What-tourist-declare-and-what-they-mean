"""Stage 1: ingest Eurobarometer 499 (ZA7807) and build the baseline table.

Reads the SPSS microdata, keeps the target, the country and the four
demographics, drops incomplete rows and community codes outside 1-3, and
encodes the features exactly as in the thesis analyses:
age and education as numbers, community type as two dummies (rural, town;
large town is the reference) and occupation as one-hot dummies (first
category dropped).

Run: python -m src.data
"""

import sys

import pandas as pd

from src import config
from src.logs import check, get_logger


def build(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw survey columns and encode the baseline features, one row each."""
    keep = [config.GROUP, config.TARGET] + config.DEMOGRAPHICS
    t = raw.dropna(subset=keep)
    t = t[t["d13"].isin([1, 2, 3])]

    out = pd.DataFrame(
        {
            "respondent_id": t["uniqid"].astype(int).values,
            "country": t[config.GROUP].astype(str).values,
            "y": t[config.TARGET].astype(int).values,
            "d1": t["d1"].astype(float).values,
            "d4": t["d4"].astype(float).values,
            "is_rural": (t["d13"] == 1).astype(float).values,
            "is_town": (t["d13"] == 2).astype(float).values,
        }
    )
    d5 = pd.get_dummies(t["d5"].astype(int), prefix="d5", drop_first=True)
    return pd.concat([out, d5.astype(float).reset_index(drop=True)], axis=1)


def main() -> None:
    """Read the SPSS file, build the table, check its assumptions and save it."""
    log = get_logger("data")
    if config.SYNTHETIC_FALLBACK:
        log.warning(
            "licensed file data/raw/ZA7807.sav not found: running on the committed "
            "SYNTHETIC data (data/README.md). These results only show that the code "
            "runs; the thesis results are in docs/real_run/."
        )
    if not config.RAW_SAV.exists():
        log.error("raw data not found: %s", config.RAW_SAV)
        sys.exit(
            f"Raw data not found: {config.RAW_SAV}\n"
            "Download ZA7807 (Flash Eurobarometer 499) in SPSS format from GESIS\n"
            "(doi:10.4232/1.13878, free registration) and save it there,\n"
            "or point EB499_SAV to it. See data/README.md.\n"
            "Without it, `make synthetic` runs the same pipeline on generated data."
        )
    import pyreadstat

    log.info("reading %s (%s)", config.RAW_SAV, config.DATA_LABEL)
    cols = ["uniqid", config.GROUP, config.TARGET] + config.DEMOGRAPHICS
    raw, _ = pyreadstat.read_sav(str(config.RAW_SAV), usecols=cols)
    table = build(raw)

    # key assumptions of the baseline table
    check(log, table["y"].isin([0, 1]).all(), "target q5.4 is binary 0/1")
    check(log, bool(table.notna().all().all()), "no missing values after cleaning")
    check(log, table["respondent_id"].is_unique, "one row per respondent")
    check(log, set(table["country"]) <= set(config.COUNTRY_FOLDS),
          "every country has a fixed fold in config.COUNTRY_FOLDS")

    config.PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.PROCESSED, index=False)
    log.info(
        "%d respondents read, %d kept (%d dropped: missing value or community "
        "code outside 1-3), %d countries, %.1f%% positive -> %s",
        len(raw), len(table), len(raw) - len(table), table["country"].nunique(),
        100 * table["y"].mean(), config.PROCESSED,
    )


if __name__ == "__main__":
    main()
