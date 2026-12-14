# Analysis

The analyses of the Technical Report (TR), on top of the baseline pipeline in [`../src/`](../src).
Research question: can the willingness to travel more sustainably be predicted for respondents of
countries a model has never seen, and which variables drive the prediction?

## Ten scripts, one per section

| # | Script | Section | What it contains |
|---|---|---|---|
| 1 | `dataset.py` | Dataset reading and cleaning | `Survey`: the sample (N = 25,595), the 64 predictors, codes outside the scale, the response style |
| 2 | `eda.py` | Exploratory data analysis | correlations between the predictors (Spearman, within countries), VIF, shape of the response style; tetrachoric factor structure of Q5 (2021) and q8c (2016) and the Q5 loadings; correlations among the 43 response-style boxes; response style against the targets by country and across years |
| 3 | `descriptive.py` | Descriptive statistics | the sample by country, the targets and the nine Q5 option shares, the predictors, the response style, its Cronbach's alpha and the correlations between its five counts |
| 4 | `targets.py` | Target variables | q5.4 and S: how they agree, their country share raw, net of the response style, with partial pooling, and in 2016 |
| 5 | `feature_importance.py` | Feature importance | permutation importance over 20 seeds for q5.4 and S; what q6.2 and the 64 variables add beyond the response style |
| 6 | `linear_models.py` | Linear models | `LinearModel`: logistic regression (q5.4), linear regression (S) |
| 7 | `nonlinear_models.py` | Non-linear models | `XGBoostModel`: fixed settings and nested tuning |
| 8 | `validation.py` | Validation, out of country | `CountryFolds` (whole countries held out), other fold maps, random split of people |
| 9 | `evaluation.py` | Evaluation metrics | metrics and decision rule; evaluation of the linear models (with the Q7 encoding, answer-cap and "don't know" checks), then of the non-linear models; Table 2 |
| 10 | `error_analysis.py` | Error analysis | errors by demographic group (country bootstrap), by country, and the spread of country means each model predicts |

Plus `figures.py`, which draws the figures of the TR and the ELSA report from the results of the ten
scripts (it replaces `make_tr_figures.py` and `maps_tr.py`, named in the TR captions).

## The line of reasoning

Each script starts with a "Step N of 10" block: what the step before established, the question it asks,
what came out, and what the next script does with it. In short:

1. **dataset**: the sample (N = 25,595, 27 countries), 64 predictors, two targets, the response style.
2. **eda**: the predictors barely overlap; the response style goes with S between countries (ρ 0.84) and
   within them (r 0.42), but its country order changes from 2016 to 2021 (ρ 0.05); without it, one factor
   still holds half of the nine Q5 options, so S is more than ticking.
3. **descriptive**: countries differ widely; the response style is a coherent count (alpha 0.56).
4. **targets**: the country holds 20% of S and 8% of q5.4, 11% and 3% net of the response style.
5. **feature_importance**: q6.2 ranks first, but adds little beyond demographics + response style.
6. **linear_models** and 7. **nonlinear_models**: the response style does most of the work; XGBoost does
   not beat the linear model.
8. **validation**: the result holds over other country maps; knowing the country helps a little.
9. **evaluation**: Table 2 under the decision rule.
10. **error_analysis**: no group clearly predicted worse; countries in the right order, levels shrunk.

Every script starts with a docstring that says what question it answers, which choices it makes and
which TR section it reproduces; every function has its own docstring. Both model classes have the same
method, `fit_predict(X_train, y_train, X_test)`, so `validation.out_of_fold_predictions` treats them alike.

**Response style** is the number of the 43 boxes a respondent ticks outside Q5 (in Q1-Q4 and Q6): how
much a person ticks in general. The TR and the old scripts call it the "tick level".

## Setup and inputs

Python 3.13 and `pip install -r analysis/requirements-analysis.txt`. The survey files are licensed and
not in git (see [`../data/README.md`](../data/README.md)):

| File | What | How to get it |
|---|---|---|
| `../data/raw/ZA7807.sav` | Flash Eurobarometer 499 (2021) | GESIS, ZA7807 |
| `data/ZA6654_v1-0-0.sav` | Flash Eurobarometer 432 (2016), for figure 5 only | GESIS, ZA6654 |
| `data/NUTS_RG_20M_2024_3035.gpkg` | country borders for the maps | Eurostat GISCO, NUTS 2024 |
| `../data/processed/eb499_baseline.csv`, `folds.csv` | baseline table, frozen country-to-fold map | `make data split` |
| `data/checkpoint_part1.pkl` | the survey with all recoded variables | last cell of [`../notebooks/EDA_part1_construction_and_pooled_EDA.ipynb`](../notebooks/EDA_part1_construction_and_pooled_EDA.ipynb) |

## How to run

From this folder, each script on its own:

| Command | TR | Time |
|---|---|---|
| `python dataset.py` | 3.1 | seconds |
| `python descriptive.py` | 3.1, 3.7 | seconds |
| `python eda.py` | 3.7, 4.3, A2, A10; correlations after the TR | about 3 minutes |
| `python targets.py` | 4.3, A4 (needs the 2016 file) | under a minute |
| `python evaluation.py` | 4.1, Table 2, A5, A8; Q7, cap and "don't know" checks after the TR | about 10 minutes |
| `python evaluation.py --tuning` | A7 | hours |
| `python validation.py` | 3.3, 4.5, A8 | about 5 minutes |
| `python feature_importance.py` | 4.2 | about 5 minutes |
| `python feature_importance.py --permutation` | 3.6; S after the TR | about 5 minutes on 12 cores |
| `python error_analysis.py` | 4.4, A10 | about 3 minutes |
| `python figures.py` | Figures 1-5, A1; ELSA | under a minute, after evaluation.py and error_analysis.py |

Tables are printed and written to `results/` (not in git: they can be made again). The code passes
`ruff check .` and `ruff format --check .` with the settings in `ruff.toml`.

## Key choices

- **Out of country.** Ten folds of whole countries (`src/split.py`, seed 42, stratified on q5.4): a model
  is always scored on countries it never saw.
- **Two targets**: q5.4 (yes/no) and S (0-9). The TR also used S ≥ 5; it is S cut in two, so it was dropped.
- **Decision rule**, fixed before the tests: an improvement needs a mean gain ≥ 0.02 over the 10 folds and
  an exact Wilcoxon p < 0.05 (literature in the docstring of `evaluation.py`).
- **No wTPI.** The regional tourism-pressure index is not among the predictors: its values never appear in
  two countries, so a model can use it as a label of the country (TR 4.0, A1).

## Rules and their sources

Each rule was fixed before the results. The literature supports its logic; the thresholds are the thesis's own
choices, and the docstrings say where.

| Rule | Where | Source in the literature | What is the thesis's own choice |
|---|---|---|---|
| Whole countries held out (block cross-validation) | `validation.py` | Roberts et al. (2017), *Ecography* 40(8) | countries as blocks, 10 folds |
| Out-of-sample R² against the training mean | `evaluation.py` | Campbell & Thompson (2008), *Review of Financial Studies* 21(4) | — |
| Gain must be practically relevant, not only significant | `evaluation.py` | Benavoli et al. (2017), *JMLR* 18(77), Sec. 1, 2.1, 3.1 (ROPE of 1% accuracy, other domains may differ); Wasserstein & Lazar (2016) | 0.02 (AUC or R²) |
| Gain must be consistent over folds: exact Wilcoxon p < 0.05 | `evaluation.py` | Demšar (2006), *JMLR* 7, Sec. 3.1.3 | — |
| Limit: folds of one data set are not independent | `evaluation.py` | Dietterich (1998); Nadeau & Bengio (2003); Demšar (2006), Sec. 3; Benavoli et al. (2017), Sec. 2 | the p-value is read as approximate |
| Response style = boxes ticked in unrelated questions | `dataset.py` | Van Vaerenbergh & Thomas (2013); Greenleaf (1992); Rasinski et al. (1994); Smyth et al. (2006); Lau & Kennedy (2019); Krosnick (1991) | the 43 boxes |
| Response styles differ between countries | `dataset.py`, `eda.py` | Baumgartner & Steenkamp (2001); van Herk et al. (2004); Harzing (2006); He & van de Vijver (2016); Davidov et al. (2014); Ulitzsch et al. (2024) | — |
| Correlations within countries (centred ranks) | `eda.py` | Enders & Tofighi (2007), *Psychological Methods* 12(2) | — |
| Controlling for the response style | `dataset.py`, `targets.py` | Podsakoff et al. (2003), *Journal of Applied Psychology* 88(5) | — |
| S kept as a count, S ≥ 5 dropped | `targets.py` | MacCallum et al. (2002), *Psychological Methods* 7(1) | — |
| Tetrachoric correlations, KMO | `eda.py` | Olsson (1979); Kaiser (1970); Kaiser & Rice (1974) | — |
| Variance inflation factors | `eda.py` | O'Brien (2007), *Quality & Quantity* 41 | — |
| Permutation importance with a noise variable | `feature_importance.py` | Breiman (2001); Stoppiglia et al. (2003), *JMLR* 3 | 20 seeds |
| Group errors: country bootstrap | `error_analysis.py` | Field & Welsh (2007), *JRSS B* 69(3); caveat on 27 clusters: Cameron, Gelbach & Miller (2008) | 1,000 resamples |
| Group errors: no multiple-test correction, chance count reported | `error_analysis.py` | Bender & Lange (2001), *Journal of Clinical Epidemiology* 54(4) (adjust in confirmatory studies) | — |
| Groups under 300 not tested | `error_analysis.py` | AUC standard error: Hanley & McNeil (1982), *Radiology* 143(1) (SE 0.031 at 300) | 300 |
| Country levels: Lin's concordance | `error_analysis.py` | Lin (1989), *Biometrics* 45(1) | — |

## References

All checked against the publisher's or a repository's record (journal, volume, DOI); the passages behind the
decision rule (Benavoli et al., 2017; Demšar, 2006) were read in the full text.

- Baumgartner, H., & Steenkamp, J.-B. E. M. (2001). Response styles in marketing research: A cross-national investigation. *Journal of Marketing Research, 38*(2), 143–156.
- Bender, R., & Lange, S. (2001). Adjusting for multiple testing—when and how? *Journal of Clinical Epidemiology, 54*(4), 343–349. https://doi.org/10.1016/S0895-4356(00)00314-0
- Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). Time for a change: A tutorial for comparing multiple classifiers through Bayesian analysis. *Journal of Machine Learning Research, 18*(77), 1–36.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics, 90*(3), 414–427. https://doi.org/10.1162/rest.90.3.414
- Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies, 21*(4), 1509–1531.
- Davidov, E., Meuleman, B., Cieciuch, J., Schmidt, P., & Billiet, J. (2014). Measurement equivalence in cross-national research. *Annual Review of Sociology, 40*, 55–75. https://doi.org/10.1146/annurev-soc-071913-043137
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*.
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895–1923. https://doi.org/10.1162/089976698300017197
- Enders, C. K., & Tofighi, D. (2007). Centering predictor variables in cross-sectional multilevel models: A new look at an old issue. *Psychological Methods, 12*(2), 121–138.
- Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. *Journal of the Royal Statistical Society: Series B, 69*(3), 369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x
- Greenleaf, E. A. (1992). Measuring extreme response style. *Public Opinion Quarterly, 56*(3), 328–351. https://doi.org/10.1086/269326
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology, 143*(1), 29–36.
- Harzing, A.-W. (2006). Response styles in cross-national mail survey research: A 26-country study. *International Journal of Cross Cultural Management, 6*(2), 243–266.
- He, J., & van de Vijver, F. J. R. (2016). Response styles in factual items: Personal, contextual and cultural correlates. *International Journal of Psychology, 51*(6), 445–452. https://doi.org/10.1002/ijop.12263
- Kaiser, H. F. (1970). A second generation little jiffy. *Psychometrika, 35*(4), 401–415. https://doi.org/10.1007/BF02291817
- Kaiser, H. F., & Rice, J. (1974). Little Jiffy, Mark IV. *Educational and Psychological Measurement, 34*(1), 111–117. https://doi.org/10.1177/001316447403400115
- Krosnick, J. A. (1991). Response strategies for coping with the cognitive demands of attitude measures in surveys. *Applied Cognitive Psychology, 5*(3), 213–236. https://doi.org/10.1002/acp.2350050305
- Lau, A., & Kennedy, C. (2019). *When online survey respondents only "select some that apply"*. Pew Research Center.
- Lin, L. I. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics, 45*(1), 255–268. https://doi.org/10.2307/2532051
- MacCallum, R. C., Zhang, S., Preacher, K. J., & Rucker, D. D. (2002). On the practice of dichotomization of quantitative variables. *Psychological Methods, 7*(1), 19–40. https://doi.org/10.1037/1082-989X.7.1.19
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*, 239–281.
- O'Brien, R. M. (2007). A caution regarding rules of thumb for variance inflation factors. *Quality & Quantity, 41*, 673–690. https://doi.org/10.1007/s11135-006-9018-6
- Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient. *Psychometrika, 44*(4), 443–460. https://doi.org/10.1007/BF02296207
- Podsakoff, P. M., MacKenzie, S. B., Lee, J.-Y., & Podsakoff, N. P. (2003). Common method biases in behavioral research: A critical review of the literature and recommended remedies. *Journal of Applied Psychology, 88*(5), 879–903. https://doi.org/10.1037/0021-9010.88.5.879
- Rasinski, K. A., Mingay, D., & Bradburn, N. M. (1994). Do respondents really "mark all that apply" on self-administered questions? *Public Opinion Quarterly, 58*(3), 400–408. https://doi.org/10.1086/269434
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881
- Smyth, J. D., Dillman, D. A., Christian, L. M., & Stern, M. J. (2006). Comparing check-all and forced-choice question formats in web surveys. *Public Opinion Quarterly, 70*(1), 66–77. https://doi.org/10.1093/poq/nfj007
- Stoppiglia, H., Dreyfus, G., Dubois, R., & Oussar, Y. (2003). Ranking a random feature for variable and feature selection. *Journal of Machine Learning Research, 3*, 1399–1414.
- Ulitzsch, E., Henninger, M., & Meiser, T. (2024). Differences in response-scale usage are ubiquitous in cross-country comparisons and a potential driver of elusive relationships. *Scientific Reports, 14*. https://doi.org/10.1038/s41598-024-60465-0
- van Herk, H., Poortinga, Y. H., & Verhallen, T. M. M. (2004). Response styles in rating scales: Evidence of method bias in data from six EU countries. *Journal of Cross-Cultural Psychology, 35*(3), 346–360. https://doi.org/10.1177/0022022104264126
- Van Vaerenbergh, Y., & Thomas, T. D. (2013). Response styles in survey research: A literature review of antecedents, consequences, and remedies. *International Journal of Public Opinion Research, 25*(2), 195–217. https://doi.org/10.1093/ijpor/eds021
- Wasserstein, R. L., & Lazar, N. A. (2016). The ASA statement on p-values: Context, process, and purpose. *The American Statistician, 70*(2), 129–133. https://doi.org/10.1080/00031305.2016.1154108

## Other files

- `RESULTS_VERIFIED.md`: ledger of the Literature Review phase, cited by the Methodology Overview.
- Until 1 December 2026 the analyses were 33 separate scripts, whose names the TR cites, including side
  checks outside the research question (wTPI, 2016 survey, residence, Q1 block, class weights). They are
  kept in the git history: `git checkout 8c5e61f` shows them; the Midterm Review scripts are in the commit
  tagged `v1.0-final`.
