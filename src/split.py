"""Stage 2: out-of-country train/test split.

Assigns every respondent to one of 10 folds with StratifiedGroupKFold grouped by
country, so each fold's test set is a set of whole countries never seen in
training (the thesis's validation design). Fold k = test set of round k.

By default the folds are the ones used in the thesis (config.COUNTRY_FOLDS),
so results do not depend on the installed scikit-learn version.

Run: python -m src.split              (thesis folds)
     python -m src.split --recompute  (StratifiedGroupKFold, installed sklearn)
"""

import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config
from src.logs import check, get_logger


def make_folds(df: pd.DataFrame) -> np.ndarray:
    """Fold number (0-9) per row from StratifiedGroupKFold grouped by country."""
    sgkf = StratifiedGroupKFold(
        n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED
    )
    fold = np.full(len(df), -1)
    for k, (_, test) in enumerate(sgkf.split(df, df["y"], groups=df["country"])):
        fold[test] = k
    return fold


def main() -> None:
    """Attach the country folds to every respondent, check them and save folds.csv."""
    log = get_logger("split")
    df = pd.read_csv(config.PROCESSED)
    if "--recompute" in sys.argv:
        log.info("folds recomputed with the installed scikit-learn")
        df["fold"] = make_folds(df)
    else:
        missing = set(df["country"]) - set(config.COUNTRY_FOLDS)
        check(log, not missing, f"every country has a fixed fold (missing: "
                                f"{sorted(missing) or 'none'})")
        df["fold"] = df["country"].map(config.COUNTRY_FOLDS)

    # the design rests on these: whole countries held out, all folds used
    check(log, bool((df.groupby("country")["fold"].nunique() == 1).all()),
          "every country sits in exactly one fold (never in train and test)")
    check(log, df["fold"].nunique() == config.N_FOLDS,
          f"all {config.N_FOLDS} folds have test countries")

    df[["respondent_id", "country", "fold"]].to_csv(config.FOLDS, index=False)
    for k, g in df.groupby("fold"):
        log.info("fold %d: %5d test rows, countries %s", k, len(g),
                 ", ".join(sorted(g["country"].unique())))
    log.info("-> %s", config.FOLDS)


if __name__ == "__main__":
    main()
