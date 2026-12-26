# Credit Risk: Probability-of-Default Scorecard

A retail-lending PD model built the way bank credit-risk teams build them: Weight-of-Evidence binning, Information-Value feature screening, a logistic scorecard turned into points, benchmarked against XGBoost and validated with AUC, Gini and KS.

**Data:** German Credit dataset: 1,000 loan applicants, 20 attributes (account status, credit history, loan duration, amount, savings, employment, age...), 30% defaults.

**Source and credit:** Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning Repository, https://doi.org/10.24432/C5NC77 (shared openly for research and teaching). The copy used here comes from a public mirror: https://github.com/selva86/datasets. Real loan-level data from Indian banks isn't public, so this is the standard benchmark for scorecard work.

## Method
1. **Train/test split** 70/30, stratified. Every binning and WoE rule is learned on the training set only, so nothing leaks from the test set.
2. **WoE binning.** Numeric variables are split into quantile bins and categorical variables keep their levels. WoE = ln(%good / %bad) per bin, with Laplace smoothing.
3. **Information Value screening.** Features with IV < 0.02 (no predictive power) are dropped: 16 of 20 kept. The strongest are checking-account status (IV 0.63), credit history (0.25) and savings (0.22).
4. **Logistic regression on WoE features**, converted to a **points scorecard** (600 points = 50:1 good:bad odds, 20 points to double the odds).
5. **Benchmark:** XGBoost on one-hot raw features.
6. **Cut-off strategy:** approving a defaulter costs 5x as much as rejecting a good customer. The cut-off is chosen on out-of-fold training predictions and then evaluated on the test set.

## Results (test set, 300 applicants)

| Model | AUC | Gini | KS | 5-fold CV AUC |
|---|---|---|---|---|
| WoE Logistic Scorecard | 0.800 | 0.600 | 0.519 | 0.802 ± 0.030 |
| XGBoost | 0.804 | 0.609 | 0.486 | 0.764 ± 0.026 |

- The interpretable scorecard **matches XGBoost on test AUC and beats it on KS and cross-validated AUC**. On a small dataset, the regulator-friendly model costs nothing in accuracy.
- The cost-optimal PD cut-off is **0.15**. That matches the theoretical value 1/(1+5) ≈ 0.17 for a 5:1 cost ratio. It **cuts misclassification cost by 35%** versus a naive 0.5 cut-off and **reduces the default rate among approved loans from 30% to about 10%**, at the price of a 36% approval rate.

Outputs: `results/model_comparison.csv`, `results/information_value.csv`, `results/scorecard_points.csv`, `figures/`.

## Charts
![ROC curve and score distribution](figures/roc_and_score_distribution.png)
![Information Value by feature](figures/information_value.png)

## Things to be ready to discuss
- Why WoE + logistic is still standard in banking: monotone, explainable, easy to document for model validation and regulators (Basel IRB, RBI guidelines).
- What AUC, Gini (= 2·AUC − 1) and KS mean, and why accuracy is a bad metric when classes are imbalanced.
- How PD feeds into **Expected Loss = PD × LGD × EAD**.
- Limitations: small sample; WoE maps for the out-of-fold cut-off were learned on the full training set (minor leakage); no reject inference; no monitoring (PSI) over time.

## Run
```
pip install pandas numpy scikit-learn xgboost matplotlib
python scorecard.py
```
