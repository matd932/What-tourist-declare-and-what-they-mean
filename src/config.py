"""Shared settings for the thesis baseline pipeline (make data -> results).

Baseline = demographics only (age d1, age finished education d4, occupation d5,
community type d13) predicting q5.4 (willingness to travel to less visited
destinations), Eurobarometer 499, validated out-of-country: whole countries are
held out with StratifiedGroupKFold(10, shuffle, seed 42) grouped by isocntry.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Raw microdata: GESIS ZA7807 (Flash Eurobarometer 499), SPSS file.
# Not in git (licence); see data/README.md. Override with EB499_SAV=/path/file.sav
RAW_SAV = Path(os.environ.get("EB499_SAV", ROOT / "data" / "raw" / "ZA7807.sav"))

PROCESSED = ROOT / "data" / "processed" / "eb499_baseline.csv"
FOLDS = ROOT / "data" / "processed" / "folds.csv"
MODELS = ROOT / "models" / "baseline"
RESULTS = ROOT / "results"

# Synthetic mode: the same five stages run on a generated file (src/synthetic.py,
# committed in data/synthetic/) and write to separate folders, so a synthetic run
# can never overwrite or be mistaken for the real results. It is used when asked
# for (`make synthetic`, env SYNTHETIC=1) and, so that `make all` runs in a clean
# environment, when the licensed file is absent (unless SYNTHETIC=0). Every stage
# then logs a warning and all outputs are labelled SYNTHETIC.
SYNTHETIC_SAV = ROOT / "data" / "synthetic" / "ZA7807_synthetic.sav"
SYNTHETIC_FALLBACK = (
    os.environ.get("SYNTHETIC") is None
    and not RAW_SAV.exists()
    and SYNTHETIC_SAV.exists()
)
SYNTHETIC = os.environ.get("SYNTHETIC") == "1" or SYNTHETIC_FALLBACK
DATA_LABEL = (
    "SYNTHETIC data (src/synthetic.py)" if SYNTHETIC else "Eurobarometer 499 (ZA7807)"
)
if SYNTHETIC:
    RAW_SAV = SYNTHETIC_SAV
    PROCESSED = ROOT / "data" / "processed" / "synthetic" / "eb499_baseline.csv"
    FOLDS = ROOT / "data" / "processed" / "synthetic" / "folds.csv"
    MODELS = ROOT / "models" / "synthetic"
    RESULTS = ROOT / "results" / "synthetic"

PREDICTIONS = RESULTS / "baseline_predictions.csv"

SEED = 42
N_FOLDS = 10
# Hyper-parameter grid of the baseline: inverse L2 strength C of the logistic
# regression, tuned inside each training split (src/train.py, nested CV)
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
TUNING = RESULTS / "baseline_tuning.csv"
TARGET = "q5.4"
GROUP = "isocntry"
DEMOGRAPHICS = ["d1", "d4", "d5", "d13"]

# Country -> fold used for every result in D3 and RESULTS_VERIFIED.md:
# StratifiedGroupKFold(10, shuffle=True, random_state=42) under scikit-learn
# 1.5.2. Newer versions shuffle groups differently and give other folds, so the
# assignment is fixed here; `python -m src.split --recompute` rebuilds it with
# the installed scikit-learn instead.
COUNTRY_FOLDS = {
    "EE": 0, "IT": 0, "RO": 0,
    "DE": 1, "SK": 1,
    "AT": 2, "BG": 2, "IE": 2,
    "FR": 3, "NL": 3,
    "CY": 4, "DK": 4, "MT": 4,
    "LT": 5, "PL": 5, "SE": 5,
    "LV": 6, "PT": 6,
    "CZ": 7, "ES": 7, "GR": 7,
    "FI": 8, "HU": 8, "LU": 8,
    "BE": 9, "HR": 9, "SI": 9,
}

# Columns of the processed table that are not model features
ID_COLS = ["respondent_id", "country", "y"]
