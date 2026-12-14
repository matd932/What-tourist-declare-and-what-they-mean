"""Stage 5: results table and error visualisation.

Writes
  results/baseline_folds.csv     per fold: chosen C, training AUC, validation
                                 log-loss and AUC (inner CV, stage 3), test AUC,
                                 log-loss and Brier score on the held-out countries
  results/baseline_countries.csv AUC, Brier, prevalence per held-out country
  results/baseline_summary.csv   mean and SD over the 10 folds of the training,
                                 validation and test AUC, the validation and test
                                 log-loss and the test Brier score
  results/baseline_errors.png    where the baseline fails: AUC per country
                                 and calibration of the predicted probabilities
  results/baseline_confusion.csv confusion matrix and rates at two thresholds
  results/baseline_confusion.png the two confusion matrices

Confusion-matrix thresholds: 0.5 (the default) and, per fold, the share of
positives in that fold's TRAINING countries. The test countries' own share is
never used, so the threshold leaks nothing from the held-out data.

Run: python -m src.results
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from src import config  # noqa: E402
from src.logs import check, get_logger  # noqa: E402

INK, MUTED, BAR = "#1f2328", "#8c959f", "#2f6db5"


def scores(g: pd.DataFrame) -> pd.Series:
    """Size, prevalence, AUC, log-loss and Brier score of predictions `p` for `y`."""
    return pd.Series(
        {
            "n": len(g),
            "prevalence": g["y"].mean(),
            "auc": roc_auc_score(g["y"], g["p"]),
            "logloss": log_loss(g["y"], g["p"], labels=[0, 1]),
            "brier": brier_score_loss(g["y"], g["p"]),
        }
    )


def training_prevalence(pred: pd.DataFrame) -> pd.Series:
    """Per respondent: share of positives among the countries their model trained on."""
    total, n = pred["y"].sum(), len(pred)
    by_fold = pred.groupby("fold")["y"].agg(["sum", "count"])
    prev = (total - by_fold["sum"]) / (n - by_fold["count"])
    return pred["fold"].map(prev)


def confusion(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Confusion matrix and rates at threshold 0.5 and at the training prevalence."""
    rows, mats = [], {}
    rules = {"0.5": pd.Series(0.5, index=pred.index),
             "training prevalence": training_prevalence(pred)}
    for name, thr in rules.items():
        yhat = (pred["p"] >= thr).astype(int)
        m = confusion_matrix(pred["y"], yhat, labels=[0, 1])
        (tn, fp), (fn, tp) = m
        mats[name] = m
        rows.append({
            "threshold": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tp + tn) / m.sum(),
            "recall": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "predicted_positive_share": yhat.mean(),
            "majority_class_accuracy": max(pred["y"].mean(), 1 - pred["y"].mean()),
        })
    return pd.DataFrame(rows), mats


def tuning_record() -> pd.DataFrame:
    """Chosen C, training AUC, validation log-loss and AUC of each fold model."""
    rows = {}
    for k in range(config.N_FOLDS):
        saved = joblib.load(config.MODELS / f"fold_{k}.joblib")
        rows[k] = {"C": saved["C"], "train_auc": saved["train_auc"],
                   "val_logloss": saved["val_logloss"], "val_auc": saved["val_auc"]}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fold")


def plot_confusion(mats: dict) -> None:
    """Save the confusion matrices (counts and row shares) as baseline_confusion.png."""
    fig, axes = plt.subplots(1, len(mats), figsize=(9, 4))
    for ax, (name, m) in zip(axes, mats.items()):
        ax.imshow(m, cmap="Blues")
        mid = (m.min() + m.max()) / 2
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:,}\n({m[i, j] / m[i].sum():.0%} of row)",
                        ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > mid else INK)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(f"Threshold: {name}", loc="left", fontsize=10)
    fig.suptitle(f"Confusion matrices, countries held out | data: {config.DATA_LABEL}",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.RESULTS / "baseline_confusion.png", dpi=150)
    plt.close(fig)


def plot(pred: pd.DataFrame, countries: pd.DataFrame, mean_auc: float) -> None:
    """Save baseline_errors.png: AUC per held-out country and pooled calibration."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8),
                                   gridspec_kw={"width_ratios": [1.6, 1]})

    c = countries.sort_values("auc")
    ax1.bar(c.index, c["auc"] - 0.5, bottom=0.5, color=BAR, width=0.7)
    ax1.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax1.axhline(mean_auc, color=INK, lw=1)
    ax1.text(-0.5, mean_auc + 0.002, f"mean fold AUC {mean_auc:.3f}",
             ha="left", va="bottom", fontsize=8, color=INK)
    ax1.text(-0.5, 0.502, "chance", fontsize=8, color=MUTED, va="bottom")
    ax1.set_ylim(min(0.45, c["auc"].min() - 0.01), c["auc"].max() + 0.02)
    ax1.set_ylabel("Out-of-country AUC")
    ax1.set_title("AUC per held-out country", loc="left", fontsize=10)
    ax1.tick_params(axis="x", labelrotation=90, labelsize=8)

    frac_pos, mean_pred = calibration_curve(pred["y"], pred["p"], n_bins=10,
                                            strategy="quantile")
    ax2.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax2.plot(mean_pred, frac_pos, color=BAR, lw=2, marker="o", ms=5)
    lo = min(mean_pred.min(), frac_pos.min()) - 0.05
    hi = max(mean_pred.max(), frac_pos.max()) + 0.05
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xlabel("Mean predicted probability (decile)")
    ax2.set_ylabel("Observed share q5.4 = 1")
    ax2.set_title("Calibration (pooled out-of-country)", loc="left", fontsize=10)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d0d7de", lw=0.5)
        ax.set_axisbelow(True)
    fig.suptitle("Baseline (demographics only) on q5.4, countries held out"
                 f" | data: {config.DATA_LABEL}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.RESULTS / "baseline_errors.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Build the results tables and figures from the out-of-country predictions."""
    log = get_logger("results")
    pred = pd.read_csv(config.PREDICTIONS)
    check(log, bool((pred.groupby("fold")["y"].nunique() == 2).all()),
          "every held-out fold contains both classes (AUC is defined)")

    folds = tuning_record().join(pred.groupby("fold")[["y", "p"]].apply(scores))
    folds = folds.rename(columns={"auc": "test_auc", "logloss": "test_logloss",
                                  "brier": "test_brier"})
    check(log, set(folds["C"]) <= set(config.C_GRID), "every chosen C is in the grid")
    countries = pred.groupby("country")[["y", "p"]].apply(scores)
    summary = folds[["train_auc", "val_auc", "test_auc", "val_logloss",
                     "test_logloss", "test_brier"]].agg(["mean", "std"]).T

    folds.to_csv(config.RESULTS / "baseline_folds.csv")
    countries.sort_values("auc").to_csv(config.RESULTS / "baseline_countries.csv")
    summary.to_csv(config.RESULTS / "baseline_summary.csv")
    plot(pred, countries, summary.loc["test_auc", "mean"])
    cm, mats = confusion(pred)
    cm.to_csv(config.RESULTS / "baseline_confusion.csv", index=False)
    plot_confusion(mats)

    log.info("data: %s", config.DATA_LABEL)
    log.info("per fold:\n%s", folds.round(3).to_string())
    log.info("AUC, mean (SD) over folds: training %.3f (%.3f), validation %.3f "
             "(%.3f), test %.3f (%.3f)",
             *summary.loc[["train_auc", "val_auc", "test_auc"]].values.ravel())
    log.info("log-loss, mean (SD) over folds: validation %.4f (%.4f), test %.4f "
             "(%.4f)", *summary.loc[["val_logloss", "test_logloss"]].values.ravel())
    log.info("out-of-country (test) AUC %.3f (SD %.3f), Brier %.3f, N = %d",
             summary.loc["test_auc", "mean"], summary.loc["test_auc", "std"],
             summary.loc["test_brier", "mean"], len(pred))
    worst, best = countries["auc"].idxmin(), countries["auc"].idxmax()
    log.info("country AUC from %.3f (%s) to %.3f (%s)", countries["auc"].min(),
             worst, countries["auc"].max(), best)
    log.info("confusion matrices (countries held out):\n%s",
             cm.round(3).to_string(index=False))
    log.info("tables, baseline_errors.png, baseline_confusion.png -> %s",
             config.RESULTS)


if __name__ == "__main__":
    main()
