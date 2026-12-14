# Verified results ledger — Overtourism / q5.4 (Matteo Dalla Villa)

Compiled 2026-09-23. Every entry is a result actually run and verified in this project
(`data/checkpoint_part1.pkl` + `EDA_part2_rigorous_validated_analysis.ipynb`, env `environment`).
Scheme per entry: **method → result → interpretation**. Verdicts use the pre-registered
criterion: Stratified Group K-Fold (10 folds, whole countries held out) + paired Wilcoxon,
PASS iff mean AUC gain >= 0.02 AND p < 0.05.

Target: **q5.4** = "Travel to less visited destinations" (binary). Central predictor:
**q6.2** = "Recommendations from friends, colleagues or relatives" (interpersonal word of mouth).

> **Note on numbering (2026-10-18).** The RQ numbers in this ledger are those of the formative
> version (D2): RQ1 = interpersonal word of mouth (`q6.2`), RQ2 = regional tourism pressure (`wTPI`).
> In the Methodology Overview these are the `q6.2` and `wTPI` arms of SQ2 (RQ2: which variables
> contribute); the MO's RQ1 asks how far the disposition is predictable for unseen countries (MO §8).

---

## 1. RQ1 — interpersonal WOM predicts crowd avoidance (THE central finding)

**Method.** Baseline demographics (age d1, education d4, occupation d5, community type d13) vs
baseline + q6.2, out-of-country (Stratified Group K-Fold, 10 folds); paired Wilcoxon; plus a
country fixed-effects logit and a Mundlak within/between decomposition.

**Result.**
| Quantity | Value |
|---|---|
| Out-of-country AUC gain from q6.2 | **+0.033**, Wilcoxon **p=0.004** → **PASS** |
| Country fixed-effects coefficient | **0.42**, p<0.0001 |
| Absolute out-of-country AUC (baseline → +q6.2) | ~0.52 → ~0.57 |
| Mundlak within-country coef / between-country coef | 0.20 / 0.35 (both non-zero) |
| Country variance component (ICC) | 0.111 → 0.081 (**~27% reduction**) |

**Interpretation.** q6.2 is a genuine individual-level predictor, not a country proxy, and it is
the first variable to explain a measurable share of the large country-level heterogeneity. It is a
real effect, not a strong classifier (absolute AUC stays ~0.57): keep the two claims separate.

---

## 2. Q6 dissection — it is specifically INTERPERSONAL WOM, not eWOM (new, sharpens RQ1)

**Method.** Each Q6 information source added one at a time over the demographic baseline
(out-of-country AUC 0.5378), logistic per-fold AUC + paired Wilcoxon. Bonferroni over 8 items = 0.006.

**Result.**
| Item | Source | AUC gain | p | Verdict |
|---|---|---|---|---|
| **q6.2** | Friends, colleagues, relatives (interpersonal WOM) | **+0.036** | 0.006 | **PASS (only one)** |
| q6.5 | Online review sites (eWOM) | +0.017 | 0.014 | sig but < 0.02, fails Bonferroni |
| q6.1 | Personal experience | +0.013 | 0.020 | below threshold |
| q6.6 | Influencers / blogs (eWOM) | +0.001 | 0.23 | null |
| q6.4, q6.8, q6.9, q6.10 | provider site, agencies, tourism offices, press | <0.01 | mixed | below threshold / null |

**Interpretation.** The predictive channel is trusted interpersonal recommendation, not peer or
online information in general. Electronic WOM does not clear the bar. Mechanism: trust in
interpersonal ties. This maps onto the WOM vs eWOM literature (Andersen, 2026; Gellerstedt &
Arvemo, 2019).

---

## 3. RQ2 — regional tourism pressure (wTPI) is NOT a predictor (rejected, robustly)

**Method.** All 12 wTPI specifications (3 formulas x 4 accommodation types), out-of-country
Stratified Group K-Fold + country fixed effects. Plus two new closures: wTPI x q6.2 interaction,
and household size (d22r) as predictor/moderator.

**Result.**
| Test | Result | Verdict |
|---|---|---|
| 12 wTPI specifications, out-of-country AUC | 0.48 to 0.52 (chance) | rejected |
| Country-FE coefficient (primary spec) | ~ -0.03, p=0.128 | n.s. |
| **wTPI1 x q6.2 interaction** (logistic AUC gain) | +0.0001, Wilcoxon p=1.00 | null |
| wTPI1 x q6.2 (FE logit, country-clustered) | coef -0.041, p=0.089 | n.s. |
| wTPI2 / wTPI3 x q6.2 interaction | p=0.42 / p=0.65 | null |
| Household size (d22r) added | AUC gain -0.0003, p=0.77 | null |
| q6.2 x household size interaction (FE logit) | all p > 0.5 | null |

**Interpretation.** The wTPI null is now closed from every angle tested: direct, as moderator, and
via household composition. q6.2's effect is robust and NOT moderated by regional pressure — this
strengthens RQ1. wTPI belongs in an appendix as a rigorously excluded alternative.

---

## 3b. wTPI is not significant WITHIN countries either (four schemes)

**Method.** The out-of-country design could in principle hide a within-country effect with
country-varying slopes. Tested with four schemes distinct from out-of-country. Note: wTPI is
constant within one NUTS2 region, so "within" means within-country (across a country's regions);
70% of wTPI variance is within-country, so real variation exists to exploit.

**Result.**
| Scheme | Result | Verdict |
|---|---|---|
| Mundlak / country fixed effects (within-country coef) | -0.019, p=0.21 (between +0.022, p=0.13) | null |
| Within-country predictive validation (standard 10-fold, country dummies in baseline, add within-country wTPI) | AUC 0.6724 → 0.6724, gain +0.0001, p=0.43 | null |
| Per-country logistic slopes (19 countries) | 1 nominally significant (Poland, negative, chance rate); signs 8 pos / 11 neg | null / random |
| Random-slope heterogeneity (LPM) | no slope variance across countries (convergence caveat; scheme 3 is the robust evidence) | no heterogeneity |

**Interpretation.** The out-of-country group-fold was NOT hiding a within-country effect: there is
no within-country effect, and none masked by opposite-signed slopes. This closes RQ2 from the
within-country side as well, pre-empting the "maybe it works inside countries" objection.

---

## 4. wTPI IS a valid spatial indicator (the necessary nuance)

**Method.** Global and local Moran's I (LISA) on wTPI1 (`wTPI_aggregate`, occupancy vs capacity)
at its native NUTS2 level; log scale; k=6 and k=3 nearest neighbours; 99,999 permutations; BH-FDR
on local tests. Repeated for accommodation-type specifications.

**Result.**
| Specification | Global Moran k=6 | k=3 | Local hotspots (FDR, k=6) |
|---|---|---|---|
| wTPI1 aggregate | 0.29 (p=0.001) | 0.31 | 7 HH (Greek cluster), 0 at k=3 |
| hotel only | 0.33 | 0.37 | 3 HH (central France) |
| bnb only | 0.42 | 0.44 | 11 HH (North / Atlantic Europe) |
| no camping | 0.36 | 0.40 | 9 HH (Sweden, Atlantic France, Denmark) |
| Residual-adjusted, 3 formulas (NUTS2) | 0.27 to 0.35 (p=0.001) | — | — |

Hotspot overlap between accommodation specifications: **Jaccard 0.00 (zero overlap)**.

**Interpretation.** Global spatial clustering is significant and robust for every specification, so
the wTPI is construct-valid: it captures where tourism concentrates. BUT the local hotspot geography
is entirely specification-dependent — aggregate = Greece, hotel = central France, bnb = Northern
Europe — so any hotspot claim must state its specification. Big cities (Barcelona, Paris, Venice,
Rome, Madrid) are never local hotspots under wTPI1 because occupancy nets out large capacity.

---

## 5. Why the pressure cannot predict the attitude (mechanistic explanation of the null)

**Method.** Variance decomposition (between vs within country) and within-country Moran's I for both
wTPI and q5.4 at NUTS2 (k=6).

**Result.**
| Variable | Between-country | Within-country | Within-country Moran's I |
|---|---|---|---|
| q5.4 (attitude) | 78% | 22% | ~0.00 (n.s.) |
| wTPI (pressure) | 32% | 68% | 0.036 (n.s.) |

**Interpretation.** Mirror image: the attitude is a national phenomenon, the pressure is
sub-national. The only axis they share is the country level, which out-of-country CV and fixed
effects deliberately remove — so nothing is left to correlate, and out-of-country AUC collapses to
~0.51. The null is structural, not a measurement failure. Strong Discussion material.

---

## 6. Tourism intensity at NUTS3 (complementary, standard indicator)

**Method.** Tourism intensity = overnight stays / resident population at NUTS3 (standard Eurostat
measure; Batista e Silva et al., 2018; Zheng & Zhou, 2026). Global + local Moran, FDR.

**Result.** Global Moran's I = 0.37 (k=6), 0.43 (k=3), p=0.001; hotspots a nested subset under
stricter k. NOTE: this is a DIFFERENT variable from wTPI1 (nights/population, not occupancy/capacity;
NUTS3, not NUTS2). Running wTPI1 itself at NUTS3 by spreading NUTS2 values inflates Moran to 0.66-0.75
artificially (identical values within NUTS2) — not a valid test.

**Interpretation.** A finer-scale, complementary view of tourism concentration. Descriptive only;
report explicitly as tourism intensity, not as the model's wTPI.

---

## 7. Explored and set aside (report as checked, not as findings)

| Item | Why not used |
|---|---|
| q1.8 / q1.9 (health/safety, tourism impact) | AUC gain 0.086-0.087 but confounded with COVID "avoid gatherings" directive; content-overlap risk. Excluded. |
| Household size (d22r) | null (section 3) |
| wTPI NUTS3 "per capita" proxy | superseded / relabelled as tourism intensity (section 6) |
| Papadopoulou et al. (2023) | fabricated attribution, removed from all documents |

**Candidates now tested (see §14):** q2.3, q3.2 and eight other demand-side variables were run through
the rigorous pipeline. None beats q6.2 cleanly and independently; price-sensitivity is a clean null.

---

## 8. Verified supporting literature (read, not summary-only)

| Paper | What it actually supports |
|---|---|
| Andersen (2026), *Int. J. Hospitality Management* | WOM tourism literature dominated by eWOM; interpersonal WOM understudied but more credible and central to trip planning → the gap this project fills |
| Deb et al. (2026), *J. Open Innovation* | tourism eWOM modelled as an adoption outcome, not a predictor of avoidance |
| Gellerstedt & Arvemo (2019), *IT & Tourism* | experiment: one friend's recommendation can outweigh an online review majority |
| Buitrago & Yniguez (2021); Batista e Silva et al. (2018) | percentile / relativised construction basis for the wTPI |
| Milgram (1970); Gossling et al. (2020); Karatsoli et al. (2024) | habituation mechanism, re-tested and not confirmed at individual level |

---

## 10. Error analysis — reported model (baseline + q6.2), out-of-country OOF

**Method.** Out-of-fold predictions from Stratified Group K-Fold (whole countries held out); AUC,
Brier score and base rate disaggregated by protected category and by country.

**Result.** Overall out-of-fold AUC 0.566, Brier 0.236, base rate 0.396.
| Dimension | Range of AUC across subgroups |
|---|---|
| Gender (d2) | Female 0.564, Male 0.567, Other/PNS 0.595 |
| Age band (d1) | 0.547 (45-59) to 0.566 (60+) |
| Community type (d13) | City 0.560, Town 0.566, Rural 0.568 |
| Education (d4r2 main bands) | 0.547 to 0.561 |
| Per country (27) | 0.50 (LU) to 0.63 (DK), median 0.563; worst LU/AT/LT, best IT/FR/DK |

**Interpretation.** No systematic performance gap across protected categories (all within ~0.02 AUC)
-> no fairness red flag. The only material heterogeneity is geographic (per-country 0.50 to 0.63),
consistent with the country-dominance finding: the model works where interpersonal WOM carries signal.

---

## 11. RQ1 extension — WOM vs eWOM across targets and validation levels (new)

**Method.** Two targets from the q5 battery: q5.4 (travel to less-visited destinations) and q5.3
(take holidays off-season). Two predictors: q6.2 (interpersonal WOM) and q6.5 (eWOM, review sites).
Out-of-country AUC gain (across-country generalisation) vs country fixed-effects coefficient
(within-country) vs pooled coefficient (confounded).

**Result.**
| Target | Predictor | Out-of-country AUC gain | Verdict | Within-country FE coef |
|---|---|---|---|---|
| q5.4 (less-visited) | q6.2 interpersonal | +0.033 (p=0.002) | **PASS** | +0.42 (p<0.0001) |
| q5.4 (less-visited) | q6.5 eWOM | +0.016 (p=0.004) | fail (<0.02) | +0.25 (p<0.0001) |
| q5.3 (off-season) | q6.2 interpersonal | +0.038 (p=0.002) | **PASS** | +0.36 (p<0.0001) |
| q5.3 (off-season) | q6.5 eWOM | +0.029 (p=0.002) | **PASS** | +0.31 (p<0.0001) |

**Interpretation.** (1) q6.2 generalises across countries for BOTH behaviours -> the interpersonal
WOM effect is robust and not specific to crowd avoidance. (2) eWOM (q6.5) generalises for off-season
travel (q5.3) but NOT for crowd avoidance (q5.4) -> a target-specific eWOM effect, consistent with
review platforms carrying seasonal/price information. (3) All four associations are significant
within-country (FE coefs, p<0.0001); out-of-country generalisation is the discriminating filter.
Caveat: q5.3 and q5.4 both belong to the q5 sustainability battery (stated preparedness), so they
capture related dispositions.

---

## 12. Spatial extensions & level of the between-country variance (new)

**q5.4 vs q5.3 dependence.** phi = 0.40 (moderate), odds ratio 5.54, regional-rate Pearson r = 0.80.
Related but not collinear at the individual level, near-interchangeable at the regional level. So q6.2
(and eWOM) predicting both is **convergent validity** for a shared sustainability disposition, not two
independent findings.

**eWOM is a between-country (ecological) pattern.** Country-mean information-source reliance vs
country-mean disposition (N=27 countries): eWOM q6.5 vs q5.4 r=+0.51 (p=0.007), vs q5.3 r=+0.63
(p<0.001); interpersonal q6.2 similar (r=+0.58, +0.65). Interpretation: eWOM's mechanism operates at
the national digital-culture level — which is why it fails the individual out-of-country test yet shows
a clear between-country correlation. Ecological, descriptive (ecological-fallacy caveat).

**Supply-culture gap is not a within-country spatial effect.** Region-level (NUTS2) tests, correlation
controlled: bnb supply vs q5.4 within-country n.s. (§ earlier, p=0.17 regression); bnb vs eWOM q6.5
within-country Spearman +0.007 (p=0.92), bivariate Moran +0.040 (p=0.046, marginal); LISA mostly null
(178/192). The weak associations are between-country only. Reported as a tested, non-systematic
hypothesis.

**Takeaway.** Every within-country / regional spatial relationship is null (wTPI, bnb, bnb×disposition,
bnb×eWOM). The between-country variance in the disposition is associated with **national information
culture** (WOM/eWOM reliance), **not** physical tourism supply. Maps: `bnb_supply_culture_gap.png`,
`bnb_x_ewom_lisa.png` (both in repo). Reproduced in `EDA_part2_rigorous_validated_analysis.ipynb`
(bnb supply-gap and q5.3 eWOM-gap cells).

---

## 13. Construct: q6.2 predicts the GENERAL sustainable-travel disposition (decisive)

**Method.** (A) q6.2 (and q6.5) out-of-country AUC gain for EACH q5 facet (q5.1-q5.9). (B) Factor
analysis of the q5 battery (KMO, eigenvalues, 2-factor varimax).

**Result.** (A) q6.2 PASSES for ALL nine facets, gains +0.023 to +0.049; q5.4 is mid-pack (+0.033),
NOT privileged. Highest: local products q5.6 (+0.049), water q5.9 (+0.046), waste q5.8 (+0.040).
eWOM q6.5 is weaker/patchier (+0.008 to +0.033). (B) KMO=0.914; eigenvalues 4.01, 0.81, 0.72, …
-> the battery is essentially **unidimensional** (one general sustainability factor); q5.4 loads 0.51.

**Interpretation.** q6.2 predicts the **general sustainable-travel disposition**, not crowd avoidance
specifically — q5.4 was an arbitrary facet. This confirms the generalisation and is the correct,
stronger framing of RQ1: interpersonal WOM predicts openness to sustainable travel across all
behaviours. The overtourism link survives via the demand-redistribution facets (q5.3, q5.4). Caveat:
the association may partly reflect a shared "engaged / prosocial traveller" trait. The DV should be
reframed as the sustainable-travel disposition (battery / factor score), not q5.4 alone.

**Effect size on the aggregate disposition (honest magnitude).** Measuring the disposition as the sum
S of the 9 behaviours (not one noisy binary item) gives a clearer effect: mean S = 3.94 (q6.2=1) vs
2.89 (q6.2=0), +1.05 behaviours, **Cohen's d = 0.37** (small-to-medium); within-country country-FE OLS
q6.2 coef +0.71 behaviours (p≈1e-98); out-of-country "high disposition" (S>=5) AUC gain **+0.054**
(0.52->0.57). So q6.2 is a **real, small-to-medium** effect, not "extremely weak" — the single-item
q5.4 gain (+0.033) understated it through measurement noise. Still modest in absolute discrimination
(AUC ~0.57), and the only individual signal that survives while regional pressure sits at chance.
KMO=0.914 and first eigenvalue 4.01 (vs 0.81) confirm a single privileged scale.

---

## 14. Screen of the OTHER candidate demand-side predictors (new; closes "did you try others?")

**Method.** Ten under-tested EB499 demand-side variables, chosen by intersecting the sustainable-travel
literature (travel experience/frequency; information friction; economic/price constraint; sustainability
values; accommodation & booking channels) with the variables actually recorded in this Flash survey, run
through the project's exact out-of-country pipeline (StratifiedGroupKFold(10) grouped by `isocntry` +
paired Wilcoxon; PASS iff gain >= 0.02 AND p < 0.05). Each tested (1) over the demographic baseline and
(2) incrementally over baseline + q6.2, on two targets: `q5.4` and the aggregate disposition
`highS` (S = sum q5.1–q5.9 >= 5, base rate 0.347). Random-noise floor ~0.000. Script:
`candidate_screen.py` (deterministic, `random_state=42`). q6.2 shown as reference.

**Result (AUC gain; "over baseline" / "incremental over baseline+q6.2").**
| Candidate | over base — q5.4 | over base — highS | incr. over +q6.2 — highS | dir. (FE coef) |
|---|---|---|---|---|
| **q6.2** interpersonal WOM (ref) | +0.033 PASS | **+0.054 PASS** | +0.000 | +0.50 |
| q2.3 private accom. from owner | +0.028 PASS | +0.044 PASS | +0.019 (fail) | +0.46 |
| q7 harder-to-find sustainability info | +0.020 (p.03) | +0.041 PASS | **+0.021 (p.010)** | +0.36 |
| q4_total.2 nature most important* | +0.023 PASS | +0.037 PASS | +0.017 (fail) | +0.35 |
| q3.7 book "through someone you know" | +0.013 | +0.031 PASS | +0.012 (fail) | +0.38 |
| q3.2 online platform hotels/B&B | +0.018 | +0.031 PASS | +0.017 (fail) | +0.37 |
| q4_total.6/7/8 sustainability values* | +0.009–0.014 | +0.026–0.030 PASS | +0.014–0.017 (fail) | + |
| dx1 pre-COVID travel frequency | +0.013 | +0.023 PASS | +0.011 (fail) | more-freq → +disp. |
| **q4_total.4 price most important** | +0.002 (n.s.) | **−0.002 (null)** | −0.001 | ~0 |

\*q4_total.2/6/7/8 are sustainability-value items — same-construct with the q5 disposition, not external predictors.

**Interpretation (honest).**
1. **No other candidate is a clean independent predictor beyond q6.2.** On `q5.4` nothing clears the bar
   incrementally over baseline+q6.2; on the aggregate the only incremental PASS is q7 (info friction,
   +0.021, p=0.010), and it does **not** survive Bonferroni (20 tests, α=0.0025) and is topically
   entangled with the sustainability target (perceived difficulty finding *sustainability* info vs a
   *sustainability* disposition). Treat as suggestive, not a finding.
2. **The single-item vs aggregate contrast repeats.** Over demographics many candidates PASS on the
   cleaner aggregate but not on the noisy `q5.4` — the same measurement-noise effect that understated q6.2
   (§13). It is the aggregate disposition, not q5.4 alone, that behaves as the real DV.
3. **The candidates are largely redundant with q6.2** (each correlates only weakly with the disposition,
   r(S) ≈ 0.10–0.15, all same-signed): once q6.2 is in the model their added AUC collapses below 0.02.
   This is positive evidence for the §13 caveat — q6.2 partly indexes a broad "engaged / sustainability-
   oriented traveller" disposition that these variables also tap.
4. **Two convergent corroborations of the main story:** an interpersonal *booking* channel (q3.7, "through
   someone you know") is itself associated in the same direction as q6.2 → the interpersonal signal is not
   an artefact of one item; and more-frequent pre-COVID travellers have a slightly higher disposition
   (small, redundant with q6.2).
5. **Clean null:** price-sensitivity (q4_total.4), a demand-side economic variable, has no association
   (slightly negative on the aggregate) — a genuine negative to report alongside the wTPI null.

**Bottom line.** A systematic, pre-registered-criterion screen of ten plausible demand-side predictors
finds none that beats q6.2 cleanly and independently. This closes the "did you try other predictors?"
objection and **strengthens** (does not dilute) the reported model (country + q6.2).

**Measurement-gap corollary.** The determinants the sustainable-travel literature ranks highest —
value-belief-norm / theory-of-planned-behaviour constructs (values, norms, attitudes, perceived control;
Landon, Woosnam & Boley, 2018; Batool et al., 2023) and household income — are simply not recorded in
this Flash survey. So the modest ceiling is partly a **structural data limitation**, not only a modelling
outcome — a defensible Discussion point (also in the D2 LR measurement-gap paragraph and D3 §7).

---

## 15. Model comparison out-of-country: Logistic vs Random Forest vs XGBoost (new)

**Method.** Same 10 StratifiedGroupKFold folds (whole countries held out, seed 42) for all three learners,
demographic baseline with and without one channel; paired Wilcoxon on the 10 fold AUCs; PASS iff gain >= 0.02
AND p < 0.05. Learners with fixed (not tuned) hyper-parameters: Logistic (standardised), RF (100 trees,
depth 8, leaf 20), XGBoost (100 trees, depth 4, lr 0.05). A random-noise column is the control. Script:
`model_comparison.py` -> `model_comparison_results.csv` (run 2026-10-03).

**Result (AUC gain; baseline AUC in brackets).**
| Target | Channel | Logistic | Random Forest | XGBoost |
|---|---|---|---|---|
| q5.4 | **q6.2** | **+0.033 PASS** (0.540) | **+0.030 PASS** (0.545) | **+0.032 PASS** (0.544) |
| q5.4 | wTPI1 aggregate (N=19,979) | -0.008 | -0.008 | -0.004 |
| q5.4 | random noise | -0.001 | -0.002 | -0.003 |
| aggregate S>=5 | **q6.2** | **+0.054 PASS** (0.519) | **+0.045 PASS** (0.536) | **+0.043 PASS** (0.535) |
| aggregate S>=5 | wTPI1 aggregate (N=19,979) | -0.008 | -0.024 | -0.009 |
| aggregate S>=5 | random noise | -0.000 | +0.000 | -0.001 |

AUC with q6.2 on q5.4: 0.574 / 0.575 / 0.575; on the aggregate: 0.573 / 0.581 / 0.577. Every PASS has
Wilcoxon p = 0.002, the minimum of the exact test with 10 pairs.

**Interpretation.** (1) The q6.2 effect is not learner-specific: the three learners agree on both targets.
(2) The wTPI null is not an artefact of linearity: the two nonlinear learners also find nothing (all gains
negative). (3) Nonlinear learners add little on demographics alone (+0.005 on q5.4, +0.017 on the aggregate
baseline) and the logistic model has the largest q6.2 gain. (4) The noise control sits at about zero for all
learners; for logistic and XGBoost on q5.4 the noise Wilcoxon p is below 0.05 with a slightly negative gain
(p = 0.020 and 0.014), which shows that significance alone is not the criterion, the 0.02 gain threshold is.
Caveats: fixed hyper-parameters; the absolute AUCs of this run (0.540 -> 0.574 for q6.2 on q5.4) differ a
little from the ones quoted in section 1 and in D3 (0.538 -> 0.569); the gain (+0.033) is identical.

---

## 16. Robustness of the q6.2 / wTPI verdict: leave-one-country-out, tuned learners, Mundlak SEs (new, 2026-10-04)

**Why.** The 10 Stratified-Group folds share most of their training data, so the 10 fold-level AUC gains
are correlated and the paired Wilcoxon p is optimistic (exact minimum with 10 pairs: 2/1024 = 0.002).
The checks below use the COUNTRY as the unit, and test whether the verdict depends on the learner or on
its hyper-parameters. Code: `loco_check.py`, `grid_search_loco.py`. All gains are AUC computed WITHIN the
held-out country (gain = AUC(baseline + channel) - AUC(baseline)); baseline = demographics as in section 15.
They are not the same quantity as the fold-pooled gains of sections 1 and 15 (so +0.029 here vs +0.033 there).

### 16a. Leave-one-country-out, logistic (`loco_check_results.csv`, `loco_check_countries.csv`)
| Target | Channel | Countries | Mean gain [95% CI, bootstrap over countries] | Countries with gain > 0 | Exact sign test p | Random-effects pooled gain (I^2) |
|---|---|---|---|---|---|---|
| q5.4 | **q6.2** | 27 | **+0.0286** [+0.020, +0.037] | **23/27** | 0.0003 | +0.0283 [+0.020, +0.037] (0.39) |
| q5.4 | wTPI1 | 22 | -0.0002 [-0.001, +0.001] | 7/22 | 0.13 | -0.0001 |
| q5.4 | random noise | 27 | -0.0002 [-0.001, +0.000] | 17/27 | 0.25 | +0.0001 |
| aggregate S>=5 | **q6.2** | 27 | **+0.0330** [+0.016, +0.048] | **23/27** | 0.0003 | +0.0398 [+0.028, +0.052] (0.53) |
| aggregate S>=5 | wTPI1 | 22 | -0.0007 [-0.003, +0.001] | 8/22 | 0.29 | -0.0002 |
| aggregate S>=5 | random noise | 27 | +0.0007 [-0.001, +0.002] | 16/27 | 0.44 | +0.0006 |

- Mean within-country baseline AUC 0.537 (q5.4). q6.2 gain >= 0.02 in 18/27 countries (q5.4) and 20/27 (aggregate).
- **Stability (q6.2, q5.4):** size-weighted mean +0.0283; without Malta +0.0294; jackknife over countries
  +0.0270 to +0.0303. Countries with negative q6.2 gain: HU (-0.016), DE (-0.008), LV (-0.008), RO (-0.003).
- **Within-country permutation test** (q6.2 shuffled among respondents of the same country, whole LOCO
  procedure repeated, B = 999): observed +0.0286 vs null mean -0.0030 (SD 0.0010, max +0.0012), p = 0.001
  (the minimum possible with B = 999, i.e. p < 0.001); aggregate: observed +0.0330 vs null -0.0099 (SD 0.0032,
  max +0.0005), p = 0.001. It assumes neither independent countries nor a particular distribution.

### 16b. Same LOCO with Random Forest and XGBoost, fixed D3 hyper-parameters (`loco_check_results_rf.csv`, `loco_check_results_xgb.csv`)
| Target | Channel | Logistic | RF | XGBoost |
|---|---|---|---|---|
| q5.4 | **q6.2** | +0.029 (23/27) | +0.028 (24/27) | +0.027 (25/27) |
| q5.4 | wTPI1 | -0.000 (7/22) | -0.002 (12/22) | **-0.011** [-0.021, -0.002] (4/22, sign p 0.004) |
| q5.4 | noise | -0.000 | +0.000 | -0.003 (6/27, sign p 0.006) |
| aggregate S>=5 | **q6.2** | +0.033 (23/27) | +0.031 (23/27) | +0.031 (23/27) |
| aggregate S>=5 | wTPI1 | -0.001 (8/22) | -0.002 (9/22) | -0.017 [-0.033, -0.003] (6/22, sign p 0.053) |
| aggregate S>=5 | noise | +0.001 | -0.001 | -0.002 |

(Permutation test run only for the logistic model; RF/XGBoost were run with B = 0.)

### 16c. Nested grid search and multiverse, RF and XGBoost (`grid_*.csv`)
Pre-specified grids (not tuned on results). RF: max_depth {3, 5, 8, 12} x min_samples_leaf {20, 50, 100},
100 trees. XGBoost: max_depth {2, 4, 6} x learning_rate {0.03, 0.1} x n_estimators {100, 300}. (A) NESTED:
for each held-out country the hyper-parameters are chosen on the other countries only (inner GroupKFold(5)
over countries, objective = mean within-country AUC), baseline and baseline + channel tuned separately.
(B) MULTIVERSE: the same LOCO gain for every fixed cell, no cherry-picking.

| Learner | Target | Channel | Nested-tuned mean gain [95% CI] | Countries > 0 | Cells with mean gain >= 0.02 (range of cell means) |
|---|---|---|---|---|---|
| XGBoost | q5.4 | **q6.2** | **+0.026** [+0.017, +0.035] | 22/27 | **12/12** (+0.026 to +0.029) |
| XGBoost | q5.4 | wTPI1 | **-0.010** [-0.017, -0.004] | 5/22 | 0/12 (-0.022 to -0.008) |
| XGBoost | q5.4 | noise | -0.001 [-0.003, +0.001] | 16/27 | - |
| RF | q5.4 | **q6.2** | **+0.029** [+0.021, +0.038] | 23/27 | **12/12** (+0.026 to +0.029) |
| RF | q5.4 | wTPI1 | -0.001 [-0.004, +0.002] | 10/22 | 0/12 (-0.003 to -0.0003) |
| XGBoost | aggregate S>=5 | **q6.2** | **+0.033** [+0.017, +0.048] | 24/27 | **12/12** (+0.026 to +0.034) |
| XGBoost | aggregate S>=5 | wTPI1 | -0.010 [-0.025, +0.003] | 8/22 | 0/12 (-0.015 to -0.008) |
| RF | aggregate S>=5 | **q6.2** | **+0.027** [+0.007, +0.043] | 22/27 | **12/12** (+0.028 to +0.033) |
| RF | aggregate S>=5 | wTPI1 | -0.005 [-0.010, -0.0001] | 9/22 | 0/12 (-0.010 to -0.002) |

**Not yet run / pending:** RF with the noise channel (grid; started 2026-10-04 evening, result not yet
recorded here), permutation tests for RF/XGBoost.

**Interpretation.** (1) The q6.2 effect is not learner- or hyper-parameter-specific: it is positive in every
one of the 12 cells of both grids and its size is unchanged by nested tuning (+0.026 to +0.033). (2) The wTPI
null is not an under-tuning artefact: RF gain is ~0 in all cells; XGBoost gain is negative in all cells, i.e.
adding the wTPI hurts prediction in unseen countries (plausibly it lets the model fit country-level structure
that does not transfer; this is an interpretation, not tested). (3) Heterogeneity across countries is moderate
(I^2 about 0.4-0.5).

### 16d. Mundlak within/between decomposition with cluster-robust SEs (logit, clusters = countries)
| Variable | Sample | Within coef (SE) | Between coef (SE) [95% CI] |
|---|---|---|---|
| q6.2 | N=20,046, 22 countries | +0.188 (0.021) | +0.365 (0.099) [0.172, 0.559] |
| q6.2 | N=25,711, 27 countries | +0.190 (0.017) | +0.343 (0.088) [0.172, 0.514] |
| wTPI1 | N=20,046, 22 countries | -0.016 (0.011), p=0.16 | +0.022 (0.143), p=0.88 |
| wTPI3 | N=20,046, 22 countries | -0.0235 (0.008), p=0.004 | -0.049 (0.077), p=0.53 |

Coefficients per 1 SD (between standardised over respondents, as in the notebook). **Correction to the
notebook:** the variational-Bayes posterior SD of the between-country q6.2 coefficient (0.015 in the
multilevel cell) is about 6 times smaller than the cluster-robust SE (about 0.09-0.10); the between effect
rests on 22-27 points (ecological) and its uncertainty is larger than the notebook suggested, although the
CI still excludes 0. wTPI3 within is statistically distinguishable from 0 but negligible (OR 0.977 per SD)
and has no predictive gain. Fixed-vs-random check on the 22-country wTPI model: country effects from
dummies and from the random intercept correlate 1.000 (shrinkage slope 0.987; ~1,000 respondents per
country), so the normality assumption on the country intercepts is harmless here.

### 16e. The q5 battery: reliability, dimensionality, one anomalous country
- Cronbach alpha (= KR-20, binary items) = **0.844** (N = 25,711; mean inter-item r = 0.375); within-country
  alpha median 0.82, max 0.88. **Malta is anomalous:** alpha = -0.54, mean inter-item r = -0.04 (83% of
  pairs negative), 97% of respondents with S <= 3 and only 1.4% with S >= 4 (median across countries 41%);
  pooled alpha without Malta 0.846. Compatible with a cap on the number of answers (hypothesis, NOT
  checked against the questionnaire). Malta's q6.2 LOCO gain is small and positive (+0.007).
- Items are binary; the notebook factor analysis uses Pearson correlations. With tetrachoric correlations
  the first eigenvalue is 5.59 (second 0.67) and KMO 0.939 (Pearson: 4.01 / 0.81, KMO 0.914): the dominant
  dimension is, if anything, clearer. Wording: "one dominant dimension", not "essentially unidimensional"
  (one factor explains 37.8% of the variance; the 2-factor solution shows cross-loadings, e.g. q5.1).

### 16f. Error analysis, re-run (cell 82) with bootstrap CIs
Overall OOF AUC 0.5655, Brier 0.2361 (always predicting the base rate gives 0.396 x 0.604 = 0.239, so the
Brier improvement is about 1%). Gender 0.564 [0.553, 0.573] / 0.567 [0.557, 0.577]; age bands 0.563 / 0.556 /
0.547 [0.533, 0.560] / 0.566; community 0.560 / 0.568 / 0.566. **Education:** the three main bands 0.553 /
0.561 / 0.547, but "still in full-time education" (N = 1,661) 0.523 [0.496, 0.551], about 0.04 below the
overall AUC and not mentioned in D3. Per country: min 0.501 (LU), max 0.634 (DK), median 0.563, but the median
95% CI width is 0.076 and **7 of 27 countries (LU, AT, LT, CY, LV, PT, MT) have a CI that includes 0.5**.
Wording: "small gaps, one exception", not "no gap".

### 16g. Corrections to carry into D3 and the spoken defence
1. "pre-registered criterion" (D3 sections 0 and 3, notebook cell 74 docstring) is wrong: the 0.02 gain /
   p < 0.05 rule was adopted after a point-estimate rule proved too permissive (post hoc).
2. The Wilcoxon on the headline result uses the 10 grouped folds; D3 section 2 describes only
   `RepeatedStratifiedKFold(5x2)` (pooled stage). Many p = 0.002 are the floor of the exact test.
3. Permutation importance: `nested_group_permutation_importance` (cell 29) fits on GroupKFold(5) train folds
   and permutes columns across all rows of the held-out fold; the within-group shuffle is a different
   function (cell 30, groups = `nuts2_region`). The noise feature is one draw, `RandomState(42).normal`.
4. D3 section 3 says the logistic arm has "country fixed effects": out-of-country the logistic model has no
   country terms (a held-out country has no estimated dummy); the FE logit is the in-sample inference stage.
5. Stage of the evidence: associational. Nothing here supports causality; q6.2 may index an
   "engaged traveller" trait. The between-country effect is ecological (22-27 points).

### 16h. Candidate for replication (not obtained)
Flash Eurobarometer 432 (GESIS ZA6654, fieldwork January 2016, pre-COVID). Volume A/AA/B/C tables read:
Q9 information sources include "Recommendations of friends, colleagues or relatives" (EU28 51%); Q8C
(sustainable aspects considered when choosing the 2015 destination; asked only of travellers; "at least one"
40% of 18,861); same demographics (D1, D2, D4, D5, D13); Volume C splits by region. Microdata not downloaded
(the GESIS download did not complete), so region and weight availability are unverified. Q9 and Q8C are
"max 3 answers" items.

---

## 9. Next productive steps (ranked)

1. **Submit-ready LR**: trim the D2 document to the 700-800 word LR-only version (Problem + Literature
   Review + Key Papers + References; drop Methodology Redefinition + Future Directions, which belong to
   the separate Methodology Overview deliverable).
2. **Move to Results/Discussion**: reported model = country (fixed or multilevel) + q6.2; wTPI as
   excluded alternative in appendix; spatial analysis (sections 4-6) as descriptive/robustness.
3. **Optional depth**: rigorously test q2.3 and q3.2 with the same pipeline; report whatever comes out.
4. **Discussion anchor**: the level-mismatch result (section 5) as the mechanistic explanation of the
   wTPI null, paired with the accommodation-type spatial robustness (section 4).
5. **Literature**: group/family information search to theorise the interpersonal WOM mechanism (Andersen
   2026 is the anchor); optionally add Nakajima et al. (2011) for early online-WOM modelling.
