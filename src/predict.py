"""Stage 4: predict the held-out countries with the fitted models.

Model k scores the respondents of fold k, which it never saw in training, so
every respondent gets exactly one out-of-country probability.

Run: python -m src.predict
"""

import joblib
import pandas as pd

from src import config
from src.logs import check, get_logger
from src.train import load_table


def main() -> None:
    """Score each held-out fold with the model that never saw it; save predictions."""
    log = get_logger("predict")
    df = load_table()
    parts = []
    for k in range(config.N_FOLDS):
        saved = joblib.load(config.MODELS / f"fold_{k}.joblib")
        test = df[df["fold"] == k]
        p = saved["model"].predict_proba(test[saved["features"]].values)[:, 1]
        parts.append(test[["respondent_id", "country", "fold", "y"]].assign(p=p))

    pred = pd.concat(parts).sort_values("respondent_id")
    check(log, len(pred) == len(df) and pred["respondent_id"].is_unique,
          "every respondent gets exactly one out-of-country prediction")
    check(log, bool(pred["p"].between(0, 1).all()), "probabilities lie in [0, 1]")
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    pred.to_csv(config.PREDICTIONS, index=False)
    log.info("%d out-of-country predictions -> %s", len(pred), config.PREDICTIONS)


if __name__ == "__main__":
    main()
