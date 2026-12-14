# Predicting sustainable travel attitudes in countries a model has never seen

MSc thesis, Data Science and Society, Tilburg University (2026). Author: Matteo Dalla Villa.

Can the willingness to travel more sustainably be predicted for respondents of countries a model has
never seen, and what drives the prediction?

## Data and design

- **Flash Eurobarometer 499 (2021)**, GESIS ZA7807: 25,595 respondents, 27 EU countries, 64 predictors.
- **Two targets.** q5.4 is a yes/no item, scored with AUC. S is the number of the nine Q5 options ticked
  (0–9), scored with out-of-sample R².
- **Out of country.** Ten folds of whole countries, so a model is always scored on countries it never saw.
- **Decision rule, fixed in advance.** A model counts as better only if its mean gain is at least 0.02 and an
  exact Wilcoxon test over the ten folds gives p < 0.05.

## Methods

- **Models.** Logistic and linear regression, compared with XGBoost under nested hyperparameter tuning
  (32 settings, chosen inside the training countries only).
- **Checks.**
  - Linearity: splines, decile dummies and XGBoost on the response style.
  - Permutation importance, against a noise baseline and over 20 seeds.
  - Bias-variance decomposition and learning curves.
  - Error analysis by country and by demographic group.
  - Robustness to five other country-to-fold maps and to a random split of people.

## Findings

- Out-of-country AUC is 0.69 and R² is 0.29. XGBoost adds nothing over the linear models.
- The model is limited by bias, not variance: variance is under 2% of the error.
- Most of the signal is a **response style**: how many boxes a person ticks in the other questions
  (Cronbach's α 0.56). Beyond it, the 64 variables add little.
- Country rankings are recovered (ρ 0.85), but predicted country levels are pulled towards the EU mean.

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
