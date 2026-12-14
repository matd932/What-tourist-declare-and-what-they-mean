"""Figures of the Technical Report (TR) and the ELSA report, drawn from the results of the other scripts.

After the ten steps: it only draws; every number comes from results/ or from dataset.py.

This one script replaces make_tr_figures.py and maps_tr.py, which drew the TR figures from the output
files of the old scripts. Every plotted number comes from results/ (written by the scripts named below)
or is recomputed from the survey with the definitions of dataset.py. Only figure 1, a diagram of the
stages, has its labels typed in (N = 25,711 before cleaning, N = 25,595 after: see dataset.py).

    fig1_pipeline.png          the stages of the project (A-G)                      no data
    fig2_model_comparison.png  out-of-country scores of the Table 2 models          evaluation.py
    fig3_response_style.png    mean S by response style, with and without q6.2      recomputed
    fig4_errors.png            (a) map of predicted minus observed mean S by        error_analysis.py
                               country; (b) group AUC minus overall AUC (q5.4)
    fig5_rankings.png          position of each country among the 27: response      recomputed, 2016 and 2021
                               style 2016 and 2021, S 2021
    figA1_levels.png           observed and predicted mean S by country             error_analysis.py
    elsa_rankings.png          response-style positions 2016 and 2021 (ELSA)        recomputed, 2016 and 2021

Differences from the figures in the TR: S replaces S >= 5 (dropped, see targets.py), so figure 2 has two
panels instead of three and figures 4a and A1 show mean S instead of the share with S >= 5; the "tick
level" is called response style.

The 2016 survey (Flash Eurobarometer 432, GESIS ZA6654, file data/ZA6654_v1-0-0.sav) is used only for the
country positions of figures 5 and ELSA: respondents who took a holiday in 2015 (asked q8c), response
style = boxes ticked in q9 (1-8), q6 (1-7), q7t (1-7), q5t (1-8), q8b (1-6) and q8d (1-6). The two
surveys have different respondents, so they are compared only at country level.

Run `python figures.py` after evaluation.py and error_analysis.py. Output: results/figures/.
"""

import os

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the non-interactive backend)
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from dataset import ANALYSIS_DIR, RESULTS_DIR, Survey, Survey2016  # noqa: E402

OUT = os.path.join(RESULTS_DIR, "figures")
MAP_FILE = os.path.join(ANALYSIS_DIR, "data", "NUTS_RG_20M_2024_3035.gpkg")

INK, ACCENT, GREY, LIGHT = "#0E1116", "#FF4F1F", "#8A929E", "#E6E9EE"
plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


# ------------------------------------------------------------------ helpers
def save(fig, name):
    """Write a figure to results/figures/<name> at 200 dpi and close it."""
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def read_result(name, script):
    """Read results/<name>.csv; stop with a clear message if the script that writes it has not run."""
    path = os.path.join(RESULTS_DIR, name + ".csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run `python {script}` first")
    return pd.read_csv(path, index_col=0)


def country_map():
    """The 27 EU countries (NUTS level 0) with a two-letter code matching the survey (GR, not EL)."""
    countries = gpd.read_file(MAP_FILE)
    countries = countries[countries["LEVL_CODE"] == 0].copy()
    countries["iso"] = countries["NUTS_ID"].replace({"EL": "GR"})
    return countries


def draw_map(ax, countries, values, cmap, norm, title):
    """Colour the 27 survey countries by values (Series indexed by code); other countries in light grey."""
    shown = countries.merge(values.rename("v"), left_on="iso", right_index=True, how="inner")
    assert len(shown) == 27, len(shown)
    ax.axis("off")
    countries[~countries["iso"].isin(shown["iso"])].plot(
        ax=ax, color="0.92", edgecolor="white", linewidth=0.4
    )
    shown.plot(column="v", cmap=cmap, norm=norm, ax=ax, edgecolor="white", linewidth=0.4)
    nudge = {"MT": (0, -6e4)}
    for iso, point in shown.set_index("iso").geometry.representative_point().items():
        dx, dy = nudge.get(iso, (0, 0))
        ax.text(point.x + dx, point.y + dy, iso, fontsize=6.5, ha="center", va="center", color="0.15")
    ax.set_xlim(2.5e6, 6.6e6)
    ax.set_ylim(1.4e6, 5.5e6)
    ax.set_title(title, fontsize=10, color=INK, loc="left")


def group_panel(ax, groups):
    """Group AUC minus overall AUC for q5.4, with the 95% country-bootstrap interval (orange = flagged)."""
    tested = groups[(groups.target == "q5.4") & groups.ci_low.notna()].iloc[::-1]
    y = np.arange(len(tested))
    ax.errorbar(
        tested["difference"],
        y,
        xerr=[tested["difference"] - tested["ci_low"], tested["ci_high"] - tested["difference"]],
        fmt="none",
        ecolor=GREY,
        lw=1,
    )
    ax.scatter(
        tested["difference"], y, color=[ACCENT if f else INK for f in tested["differs"]], s=22, zorder=3
    )
    ax.axvline(0, color=GREY, lw=0.8)
    for limit in (-0.02, 0.02):
        ax.axvline(limit, color=GREY, lw=0.6, ls=":")
    ax.set_yticks(y, tested["variable"] + ": " + tested["group"], fontsize=7.5)
    ax.set_xlabel("Group AUC minus overall AUC (q5.4), 95% interval")
    ax.set_title(
        f"(b) Groups: {int(tested['differs'].sum())} of {len(tested)} flagged (orange)",
        fontsize=10,
        color=INK,
        loc="left",
    )


def country_positions(survey):
    """Country positions among the 27 (1 = lowest): mean response style 2016 and 2021, mean S 2021."""
    old = Survey2016(complete_demographics=False)  # every respondent asked q8c (took a holiday in 2015)
    style_2016 = pd.Series(old.response_style()).groupby(old.country).mean()
    frame = pd.DataFrame({"style": survey.response_style(), "S": survey.targets["S"]}, index=survey.country)
    means = frame.groupby(level=0).mean().rename(columns={"style": "style_2021", "S": "S_2021"})
    means = means.join(style_2016.rename("style_2016"), how="inner")
    assert len(means) == 27, sorted(means.index)
    return means.rank(method="average")


# ------------------------------------------------------------------ figures
def fig_pipeline():
    """Figure 1: the stages of the project, A to G."""
    stages = [
        ("A", "Data", "Flash Eurobarometer\n499, GESIS ZA7807\nOct 2021\nN = 25,711"),
        ("B", "Cleaning,\ntargets", "N = 25,595\n27 countries\nq5.4 and S\n64 variables"),
        ("C", "Out-of-country\nfolds", "10 folds of\nwhole countries\none frozen map\nfor all targets"),
        ("D", "Models", "linear baseline\nXGBoost fixed\nand nested-tuned\nrule: gain >= 0.02"),
        ("E", "Explanation", "permutation\nimportance\n20 seeds + noise"),
        ("F", "Control", "response style\n(boxes ticked\noutside q5)\nwith / without"),
        ("G", "Error\nanalysis", "groups\ncountries\ncalibration"),
    ]
    fig, ax = plt.subplots(figsize=(14, 3.4))
    ax.set_xlim(0, 7 * 1.9)
    ax.set_ylim(0, 3)
    ax.axis("off")
    for i, (letter, head, body) in enumerate(stages):
        x = i * 1.9 + 0.1
        control = letter == "F"
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.3),
                1.65,
                2.3,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                fc="#FFF1EC" if control else LIGHT,
                ec=ACCENT if control else GREY,
                lw=1.2,
            )
        )
        ax.text(x + 0.12, 2.45, letter, fontsize=14, fontweight="bold", color=ACCENT, va="top")
        ax.text(x + 0.42, 2.42, head, fontsize=9.5, fontweight="bold", color=INK, va="top", linespacing=1.1)
        ax.text(x + 0.12, 1.62, body, fontsize=8.3, color=INK, va="top", linespacing=1.35)
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x + 1.9, 1.45),
                xytext=(x + 1.67, 1.45),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2),
            )
    save(fig, "fig1_pipeline.png")


def fig_models():
    """Figure 2: out-of-country scores of the Table 2 models, with the constant reference."""
    scores = read_result("evaluation_table2_scores", "evaluation.py")
    order = [
        "demographics, linear",
        "demographics, XGBoost",
        "demographics + response style, linear",
        "64 variables, XGBoost",
        "64 variables, linear",
    ]
    scores = pd.concat(
        [pd.DataFrame({"q5.4": [0.5], "S": [0.0]}, index=["constant (training mean)"]), scores.loc[order]]
    )
    y = np.arange(len(scores))[::-1]
    colours = [ACCENT if "response style" in n else (INK if "64" in n else GREY) for n in scores.index]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, target, title, reference, limits in [
        (axes[0], "q5.4", "q5.4 (AUC)", 0.5, (0.47, 0.75)),
        (axes[1], "S", "S (out-of-sample R²)", 0.0, (-0.03, 0.36)),
    ]:
        values = scores[target].values
        ax.barh(y, values - reference, left=reference, color=colours, height=0.62)
        for yi, value in zip(y, values, strict=True):
            ax.text(value + 0.004, yi, f"{value:.3f}", va="center", fontsize=8.5)
        ax.axvline(reference, color=GREY, lw=0.8, ls="--")
        ax.set_title(title, fontsize=11, fontweight="bold", color=INK)
        ax.set_xlim(limits)
    axes[0].set_yticks(y, scores.index)
    fig.suptitle("Out-of-country performance (mean over 10 folds of whole countries)", fontsize=11, color=INK)
    fig.text(
        0.01,
        -0.03,
        "Orange: demographics + the response style (boxes ticked outside q5). "
        "Dashed line: constant reference. "
        "Source: evaluation.py.",
        fontsize=8,
        color=GREY,
    )
    fig.tight_layout()
    save(fig, "fig2_model_comparison.png")


def fig_response_style(survey):
    """Figure 3: mean S by response style (without q6.2, capped at 18), for people who mention q6.2 or not."""
    frame = pd.DataFrame(
        {
            "style": np.minimum(survey.response_style(leave_out=("q6.2",)), 18),
            "S": survey.targets["S"],
            "q62": survey.columns(["q6.2"])[:, 0],
        }
    )
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for flag, colour, label in [
        (1, ACCENT, "mentions advice from friends and relatives (q6.2)"),
        (0, INK, "does not mention it"),
    ]:
        means = frame[frame.q62 == flag].groupby("style")["S"].agg(["mean", "sem", "size"])
        means = means[means["size"] >= 50]
        ax.plot(means.index, means["mean"], color=colour, lw=2, marker="o", ms=3.5, label=label)
        ax.fill_between(
            means.index,
            means["mean"] - 1.96 * means["sem"],
            means["mean"] + 1.96 * means["sem"],
            color=colour,
            alpha=0.15,
        )
    ax.set_xlabel("Response style: boxes ticked in q1-q4 and q6 (18 = 18 or more)")
    ax.set_ylabel("Mean number of the nine q5 options ticked (S)")
    ax.set_ylim(0, 9)
    ax.set_xticks(range(0, 19, 2))
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(
        "The more boxes people tick elsewhere, the more q5 options they tick;\n"
        "mentioning q6.2 adds less than one option at the same level",
        fontsize=10.5,
        color=INK,
        loc="left",
    )
    fig.text(
        0.01,
        -0.04,
        "N = 25,595. Points with at least 50 respondents; band = 95% interval of the mean.",
        fontsize=8,
        color=GREY,
    )
    save(fig, "fig3_response_style.png")


def fig_errors(countries):
    """Figure 4: (a) map of predicted minus observed mean S by country; (b) groups, q5.4."""
    means = read_result("error_analysis_country_means", "error_analysis.py")
    means = means[means.target == "S"].set_index("country")
    groups = read_result("error_analysis_by_group", "error_analysis.py")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw=dict(width_ratios=[1, 1.1]))
    norm = Normalize(-2, 2)
    draw_map(
        a,
        countries,
        means["predicted"] - means["observed"],
        "RdBu_r",
        norm,
        "(a) Mean S: predicted minus observed\n(red: over-predicted, blue: under-predicted)",
    )
    fig.colorbar(
        ScalarMappable(norm=norm, cmap="RdBu_r"),
        ax=a,
        orientation="horizontal",
        fraction=0.04,
        pad=0.03,
        shrink=0.6,
        label="Predicted minus observed mean S (options)",
    )
    group_panel(b, groups)
    fig.text(
        0.01,
        -0.01,
        "64 variables, XGBoost, out of country, 27 countries. "
        "Orange: difference of at least 0.02 with an interval "
        "that excludes 0. Source: error_analysis.py.",
        fontsize=8,
        color=GREY,
    )
    fig.tight_layout()
    save(fig, "fig4_errors.png")


def fig_rankings(countries, positions):
    """Figure 5: country positions by response style 2016 and 2021 and by S 2021."""
    norm = Normalize(1, 27)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0))
    for ax, column, title in [
        (axes[0], "style_2016", "2016: response style\n(mean boxes ticked)"),
        (axes[1], "style_2021", "2021: response style\n(mean boxes ticked)"),
        (axes[2], "S_2021", "2021: S (q5 options ticked)"),
    ]:
        draw_map(ax, countries, positions[column], "YlOrRd", norm, title)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap="YlOrRd"),
        ax=axes,
        orientation="horizontal",
        fraction=0.05,
        pad=0.07,
        shrink=0.45,
        ticks=[1, 7, 14, 21, 27],
        label="Position of the country among the 27 (1 = lowest, 27 = highest)",
    )
    fig.text(
        0.01,
        -0.04,
        "Flash Eurobarometer 432 (2016, people who took a holiday) and 499 (2021): different respondents, "
        "country level only. Source: figures.py.",
        fontsize=8,
        color=GREY,
    )
    save(fig, "fig5_rankings.png")


def fig_levels():
    """Figure A1: observed and predicted mean S by country (order kept, levels shrunk)."""
    means = read_result("error_analysis_country_means", "error_analysis.py")
    means = means[means.target == "S"]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 9], [0, 9], color=GREY, lw=0.8, ls="--")
    ax.scatter(means.observed, means.predicted, color=ACCENT, s=26, zorder=3)
    for _, row in means.iterrows():
        ax.annotate(
            row.country,
            (row.observed, row.predicted),
            xytext=(3, 2),
            textcoords="offset points",
            fontsize=7.5,
            color=INK,
        )
    rho = spearmanr(means.observed, means.predicted).statistic
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 7)
    ax.set_xlabel("Observed mean S")
    ax.set_ylabel("Predicted mean S (out of country)")
    ax.set_title(f"Order kept, levels shrunk (rho = {rho:.2f})", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "figA1_levels.png")


def fig_elsa(countries, positions):
    """ELSA figure: country positions by response style, 2016 and 2021."""
    norm = Normalize(1, 27)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for ax, column, title in [(axes[0], "style_2016", "2016"), (axes[1], "style_2021", "2021")]:
        draw_map(ax, countries, positions[column], "YlOrRd", norm, title)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap="YlOrRd"),
        ax=axes,
        orientation="horizontal",
        fraction=0.06,
        pad=0.02,
        shrink=0.5,
        ticks=[1, 27],
        label="Country position by boxes ticked (1 = fewest, 27 = most)",
    )
    save(fig, "elsa_rankings.png")


def main():
    """Draw every figure into results/figures/."""
    survey = Survey()
    countries = country_map()
    positions = country_positions(survey)
    print(
        "Spearman rho of country response style 2016 vs 2021:",
        round(spearmanr(positions.style_2016, positions.style_2021).statistic, 3),
    )
    fig_pipeline()
    fig_models()
    fig_response_style(survey)
    fig_errors(countries)
    fig_rankings(countries, positions)
    fig_levels()
    fig_elsa(countries, positions)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
