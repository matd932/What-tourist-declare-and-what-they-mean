# How people answer, not what they mean

**Predicting sustainable travel attitudes in countries a model has never seen, and finding that a survey
records how people tick boxes as much as what they intend.**

MSc thesis, Data Science and Society, Tilburg University (2026). Author: Matteo Dalla Villa.
Slides: [`docs/Thesis_presentation_MatteoDallaVilla.pdf`](docs/Thesis_presentation_MatteoDallaVilla.pdf) ·
Report: [`docs/Technical_Report_MatteoDallaVilla.pdf`](docs/Technical_Report_MatteoDallaVilla.pdf)

## The story

**The problem.** Overtourism puts too many people in too few places. Targeting policy needs to know
which Europeans are willing to change how they travel, before they choose where to go.

**The question.** Flash Eurobarometer 499 asked 25,595 people in 27 countries whether they would change
their travel habits to be more sustainable. Can their answers be predicted for a country the model has
**never seen**, and what drives the prediction?

**What happened.**

1. A model trained on 64 survey variables predicts unseen countries moderately: AUC 0.70, R² 0.29.
   A tree model (XGBoost) does no better than a linear one.
2. The top variable is friends' advice. But people who tick friends' advice tick many other boxes too.
3. Count the boxes a person ticks in the other questions: their **response style**. This one count, plus
   six demographics, does almost the work of all 64 variables (AUC 0.686 vs 0.699).
4. Once the response style is known, friends' advice adds only 0.006 AUC. Country differences shrink too:
   the country explains 20% of the variance in options ticked, and 11% once the response style is removed.

**What it means.** For a policy maker, a tick can be a real intention or a habit of ticking. Part of what
looks like an attitude, or a difference between countries, is **how people answer the survey**. Better
predictions need better survey design, not more complex models.

## How it was tested

- **Out of country.** Ten folds of whole countries: every score comes from countries the model never saw.
- **Two targets.** q5.4 ("travel to less visited destinations", yes/no, AUC) and S, the number of the nine
  sustainable options ticked (0–9, out-of-sample R²).
- **Decision rule, fixed in advance.** A gain counts only if it is at least 0.02 and consistent across folds
  (exact Wilcoxon p < 0.05).
- **Models.** Logistic and linear regression against XGBoost with nested tuning (32 settings, chosen inside
  the training countries only).
- **Checks.** Linearity (splines, decile dummies), permutation importance against a noise column over
  20 seeds, bias-variance decomposition and learning curves (the model is bias-limited: variance is under
  2% of the error), error analysis by country and group (country order right, ρ 0.85, levels pulled to the
  EU mean), and robustness to five other country-to-fold maps.

## Repository

| Folder | Content |
|---|---|
| `src/` | baseline pipeline, five `make` stages: data, split, train, predict, results |
| `analysis/` | the thesis analyses, eleven scripts; see [`analysis/README.md`](analysis/README.md) |
| `analysis/results/` | aggregate tables and figures (no respondent-level data) |
| `notebooks/` | construction of the recoded variables (outputs cleared) |
| `docs/` | Technical Report, presentation, literature review, methodology, record of the run on the real data |
| `tests/` | pipeline tests on synthetic data |

## Reproduce

The survey is licensed and is not in this repository. Download **ZA7807** from GESIS and place it at
`data/raw/ZA7807.sav` (see [`data/README.md`](data/README.md)). Then:

```bash
pip install -r requirements.txt
make all              # baseline pipeline: stages 1-5
cd analysis && python evaluation.py   # and the other scripts, see analysis/README.md
```

Without the licensed file, `make synthetic` runs the same pipeline on generated data
(`data/synthetic/`, invented distributions, no real respondents). It only checks that the code runs.

## Licence and citation

Code: GPL-3.0 (`LICENSE`). Data: © European Commission, distributed by GESIS (doi:10.4232/1.13878).
