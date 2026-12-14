"""Logging and assumption checks shared by the five pipeline stages.

Every stage logs to the console and to logs/pipeline.log (logs/pipeline_synthetic.log
in synthetic mode); logs/ is not in git, the committed evidence of the real run is
docs/real_run/make_all_real.log. `check` records each key assumption that holds
and stops the pipeline with a clear error when one does not.
"""

import logging
import sys

from src import config

LOG_FILE = config.ROOT / "logs" / (
    "pipeline_synthetic.log" if config.SYNTHETIC else "pipeline.log"
)
FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"


def get_logger(stage: str) -> logging.Logger:
    """Logger for one stage (data, split, train, predict, results, synthetic)."""
    log = logging.getLogger(stage)
    if not log.handlers:
        log.setLevel(logging.INFO)
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        for handler in (logging.StreamHandler(sys.stdout),
                        logging.FileHandler(LOG_FILE, encoding="utf-8")):
            handler.setFormatter(logging.Formatter(FORMAT, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(handler)
        log.propagate = False
    return log


def check(log: logging.Logger, ok: bool, assumption: str) -> None:
    """Log a key assumption as passed, or log it and stop the pipeline if it fails."""
    if ok:
        log.info("check passed: %s", assumption)
    else:
        log.error("check FAILED: %s", assumption)
        raise AssertionError(assumption)
