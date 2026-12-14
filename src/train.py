"""Stage 3: tune and fit the baseline model on each training split (nested CV).

Baseline = StandardScaler + LogisticRegression on the demographics only, one
model per outer fold: model k is trained on all countries outside fold k.

The only hyper-parameter, the inverse L2 strength C (config.C_GRID), is chosen
inside each training split. Inner validation = leave one training fold out: the
9 training folds take turns as the validation set, so validation, like the test,
is always on whole countries the model has not seen. The C with the lowest mean
validation log-loss is refitted on all 9 training folds. Log-loss, not AUC,
picks C: AUC ignores calibration and keeps rising as C -> 0, where every
prediction collapses to the training base rate; log-loss scores both ranking and
calibration and has its minimum inside the grid. The validation AUC of every C is
recorded as well. The test countries of fold k
are never used for tuning, so the test AUC of stage 5 stays out of sample.

Writes the 10 models to config.MODELS and the validation log-loss and AUC of
every C in every fold to config.TUNING (results/baseline_tuning.csv).

Run: python -m src.train
"""

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.logs import check, get_logger


def make_model():
    """Untuned baseline pipeline: standardise the features, then logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def load_table() -> pd.DataFrame:
    """Processed table of stage 1 with the fold of stage 2 attached (same row order)."""
    df = pd.read_csv(config.PROCESSED)
    folds = pd.read_csv(config.FOLDS)
    assert (df["respondent_id"].values == folds["respondent_id"].values).all()
    df["fold"] = folds["fold"].values
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model features: every column except ids, target, country and fold."""
    return [c for c in df.columns if c not in config.ID_COLS + ["fold"]]


def tune(train: pd.DataFrame, features: list[str]) -> GridSearchCV:
    """Choose C by inner validation log-loss on the training split; refit on all.

    `train` holds the training rows of one outer fold. Its `fold` column (the
    outer fold of each country) defines the inner splits, so every inner
    validation set is a group of whole countries.
    """
    search = GridSearchCV(
        make_model(),
        {"logisticregression__C": config.C_GRID},
        scoring={"auc": "roc_auc", "logloss": "neg_log_loss"},
        refit="logloss",
        cv=LeaveOneGroupOut(),
    )
    return search.fit(train[features].values, train["y"].values,
                      groups=train["fold"].values)


def main() -> None:
    """Tune, fit and save one model per outer fold; log the validation scores."""
    log = get_logger("train")
    df = load_table()
    features = feature_columns(df)
    check(log, "y" not in features and "country" not in features,
          "target and country are not features")
    log.info("%d features: %s", len(features), ", ".join(features))
    log.info("grid C = %s, inner validation: leave one training fold out",
             config.C_GRID)
    config.MODELS.mkdir(parents=True, exist_ok=True)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    grid = []
    for k in range(config.N_FOLDS):
        train = df[df["fold"] != k]
        test_countries = set(df.loc[df["fold"] == k, "country"])
        check(log, not set(train["country"]) & test_countries,
              f"fold {k}: no held-out country in the training or validation rows")
        search = tune(train, features)
        best_c = search.best_params_["logisticregression__C"]
        check(log, search.n_splits_ == config.N_FOLDS - 1,
              f"fold {k}: {search.n_splits_} inner validation splits, whole countries")
        model = search.best_estimator_
        best = search.best_index_
        cv = search.cv_results_
        val_auc = cv["mean_test_auc"][best]
        val_logloss = -cv["mean_test_logloss"][best]
        p_train = model.predict_proba(train[features].values)[:, 1]
        train_auc = roc_auc_score(train["y"], p_train)
        grid += [{"fold": k, "C": c, "val_logloss": -ll, "val_auc": auc,
                  "val_auc_sd": sd, "chosen": i == best}
                 for i, (c, ll, auc, sd) in enumerate(zip(
                     cv["param_logisticregression__C"], cv["mean_test_logloss"],
                     cv["mean_test_auc"], cv["std_test_auc"]))]
        joblib.dump({"model": model, "features": features, "C": best_c,
                     "val_auc": val_auc, "val_logloss": val_logloss,
                     "train_auc": train_auc},
                    config.MODELS / f"fold_{k}.joblib")
        log.info("fold %d: C = %g, validation log-loss %.4f, AUC %.3f; training "
                 "AUC %.3f (%d rows, %d countries)", k, best_c, val_logloss,
                 val_auc, train_auc, len(train), train["country"].nunique())
    pd.DataFrame(grid).to_csv(config.TUNING, index=False)
    log.info("%d models -> %s; validation scores of every C -> %s",
             config.N_FOLDS, config.MODELS, config.TUNING)


if __name__ == "__main__":
    main()
