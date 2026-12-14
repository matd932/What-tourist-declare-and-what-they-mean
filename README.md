# How people answer, not what they mean: a response style predicts sustainable-travel attitudes as well as 64 survey questions

MSc Thesis, Data Science & Society, Tilburg University (2026) · [GitHub](https://github.com/matd932/Real-attitude-or-a-response-style-)

Overtourism puts too many people in too few places, and policy needs to know who is willing to travel
differently. I asked whether that willingness can be predicted for people in a country a model has never
seen, and what drives the prediction.

- Built a reproducible ML pipeline (Python, scikit-learn, XGBoost, make, Git) on Flash Eurobarometer 499:
  **25,595 respondents, 27 countries, 64 predictors**. Two targets: travelling to less visited destinations
  (binary, AUC) and the number of sustainable options ticked (0–9, out-of-sample R²).
- Evaluated generalisation to **unseen countries** with grouped 10-fold CV, **nested hyperparameter tuning**
  (32 configurations) and a decision rule fixed in advance: gain ≥ 0.02 and an exact Wilcoxon test across folds.
- Benchmarked logistic and linear regression against gradient boosting, with linearity checks, permutation
  importance against a noise baseline, a **bias-variance decomposition**, learning curves and country-level
  error analysis.
- **Findings:**
  - Out-of-country AUC 0.70 and R² 0.29. XGBoost adds nothing over linear models; the model is
    bias-limited, with variance under 2% of the error.
  - Friends' advice ranks first, but mostly because people who mention it tick more boxes in general.
  - A single **response style**, the number of boxes ticked in the other questions, plus demographics does
    almost the work of all 64 variables (AUC 0.686 vs 0.699).
  - The model ranks countries correctly (ρ 0.85) but pulls their levels towards the EU average.
  - For a policy maker, a tick can be a real intention or a habit of ticking: part of what looks like an
    attitude, or a country difference, is how people answer the survey.
