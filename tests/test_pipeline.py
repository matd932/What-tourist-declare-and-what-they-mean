import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import build
from src.logs import check, get_logger
from src.split import make_folds
from src.synthetic import generate


def _synthetic_flag(**env):
    import os
    import subprocess
    import sys

    run_env = {k: v for k, v in os.environ.items() if k != "SYNTHETIC"}
    run_env.update(env)
    out = subprocess.run(
        [sys.executable, "-c", "from src import config; print(config.SYNTHETIC)"],
        capture_output=True, text=True, env=run_env, cwd=config.ROOT, check=True,
    )
    return out.stdout.strip()


def test_synthetic_mode_only_when_asked_or_when_the_real_file_is_missing():
    missing = str(config.ROOT / "data" / "raw" / "no_such_file.sav")
    # clean clone, no licensed file: make all falls back to the synthetic data
    assert _synthetic_flag(EB499_SAV=missing) == "True"
    # the fallback can be switched off, and the real file is used when present
    assert _synthetic_flag(EB499_SAV=missing, SYNTHETIC="0") == "False"
    assert _synthetic_flag(SYNTHETIC="1") == "True"


def test_check_stops_the_pipeline_when_an_assumption_fails():
    log = get_logger("test")
    check(log, True, "an assumption that holds")  # logs and continues
    with pytest.raises(AssertionError, match="a broken assumption"):
        check(log, False, "a broken assumption")


def test_synthetic_file_matches_the_real_schema_and_cleaning():
    raw = generate()
    # same columns and codes that src/data.py reads from ZA7807
    expected = ["uniqid", config.GROUP, config.TARGET] + config.DEMOGRAPHICS
    assert list(raw.columns) == expected
    assert set(raw[config.GROUP]) == set(config.COUNTRY_FOLDS)
    assert set(raw[config.TARGET].unique()) <= {0.0, 1.0}
    table = build(raw)
    # cleaning drops exactly the rows with a missing value or community code 8
    dropped = raw["d4"].isna() | (raw["d13"] == 8)
    assert len(table) == (~dropped).sum()
    assert table["country"].nunique() == 27


def test_build_drops_incomplete_and_invalid_community():
    raw = pd.DataFrame(
        {
            "uniqid": [1, 2, 3, 4],
            "isocntry": ["NL", "NL", "IT", "IT"],
            "q5.4": [1.0, 0.0, np.nan, 1.0],
            "d1": [30.0, 40.0, 50.0, 60.0],
            "d4": [18.0, 22.0, 16.0, 20.0],
            "d5": [1.0, 2.0, 1.0, 3.0],
            "d13": [1.0, 2.0, 3.0, 8.0],
        }
    )
    table = build(raw)
    # row 3 has no target, row 4 has community code 8 (DK)
    assert table["respondent_id"].tolist() == [1, 2]
    assert table["is_rural"].tolist() == [1.0, 0.0]
    assert table["is_town"].tolist() == [0.0, 1.0]


def test_split_never_puts_a_country_in_two_folds():
    rng = np.random.default_rng(0)
    countries = [f"C{i:02d}" for i in range(27)]
    df = pd.DataFrame(
        {
            "country": rng.choice(countries, size=2000),
            "y": rng.integers(0, 2, size=2000),
        }
    )
    df["fold"] = make_folds(df)
    assert (df["fold"] >= 0).all()
    assert (df.groupby("country")["fold"].nunique() == 1).all()
    assert df["fold"].nunique() == 10


def test_thesis_folds_cover_27_countries_in_10_folds():
    assert len(config.COUNTRY_FOLDS) == 27
    assert sorted(set(config.COUNTRY_FOLDS.values())) == list(range(10))


def test_tuning_validates_on_whole_training_folds_only():
    from src.train import tune

    rng = np.random.default_rng(1)
    n = 600
    train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                          "fold": rng.integers(1, 4, size=n)})  # fold 0 = test, absent
    train["y"] = (train["x1"] + rng.normal(size=n) > 0).astype(int)
    search = tune(train, ["x1", "x2"])
    # one inner validation split per training fold, a C from the grid, refitted
    assert search.n_splits_ == 3
    assert search.best_params_["logisticregression__C"] in config.C_GRID
    assert search.best_score_ < 0  # negative log-loss of the chosen C
    assert 0.5 < search.cv_results_["mean_test_auc"][search.best_index_] <= 1.0
    proba = search.best_estimator_.predict_proba(train[["x1", "x2"]].values)
    assert proba.shape == (n, 2)
