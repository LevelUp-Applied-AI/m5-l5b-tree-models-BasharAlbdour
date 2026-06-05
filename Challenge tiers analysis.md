# Lab 5B — Challenge Extensions Analysis
## Tier 1 (Threshold Tuning) + Tier 2 (Permutation Importance) + Tier 3 (Custom Voting Ensemble)
 
---
 
## Tier 1 — Threshold Tuning
 
### Setup
- Model: RF Balanced (`class_weight='balanced'`, `max_depth=10`)
- Threshold sweep: 0.10 to 0.90 in steps of 0.05
- Metrics computed at each threshold: Precision, Recall, F1
### Results
 
| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.10 | 0.22 | ~1.00 | 0.36 |
| 0.15 | 0.25 | 0.95 | 0.39 |
| 0.20 | 0.27 | 0.86 | 0.41 |
| 0.25 | 0.29 | 0.80 | 0.42 |
| 0.30 | 0.31 | 0.73 | 0.44 |
| **0.35** | **0.34** | **0.68** | **0.454** |
| 0.40 | 0.35 | 0.63 | 0.45 |
| 0.45 | 0.36 | 0.56 | 0.44 |
| 0.50 | 0.36 | 0.41 | 0.38 |
| 0.60 | 0.46 | 0.23 | 0.20 |
| 0.70+ | 0.65+ | <0.10 | <0.10 |
 
- **Best F1 threshold: 0.35** (F1 = 0.454)
- **≥80% recall threshold: 0.10**
### Analysis
 
**Best F1 threshold — 0.35:**
The F1-maximizing threshold of 0.35 sits below the default 0.5 because the dataset is
imbalanced (~16% churn rate). At 0.5, the model is too conservative — it misses most
churners to protect precision. Lowering to 0.35 catches ~68% of churners while keeping
precision at 0.34, a tradeoff that balances both sides of the F1 equation better than
any other single threshold.
 
**≥80% recall threshold — 0.10:**
At threshold 0.10 the model flags nearly every customer as a churn risk, achieving
recall of ~100% but precision collapses to ~0.22. This means 78% of flagged customers
were never going to churn. This threshold is only appropriate if the cost of a missed
churner is catastrophically high AND the cost of a false positive is near zero — which
is rarely true in practice.
 
**Business recommendation — 200 customers/month budget:**
The recommended threshold is **0.35**. At threshold 0.10, the model would flag 600+
customers but Petra can only contact 200 — the majority of those calls would land on
non-churners, wasting the retention budget. At threshold 0.35, precision is 0.34,
meaning roughly 1 in 3 contacted customers is a real churner — a much better use of
a constrained outreach capacity. Threshold 0.10 is only worth considering if retention
calls cost nothing and losing a customer is extremely costly, which is not the typical
business case.
 
---
 
## Tier 2 — Permutation Importance vs MDI
 
### Setup
- Model: RF Balanced (`class_weight='balanced'`, `max_depth=10`)
- MDI: `model.feature_importances_` (built into sklearn RF)
- Permutation: `sklearn.inspection.permutation_importance` on test set,
  `n_repeats=30`, `scoring='average_precision'`
### Rankings Comparison
 
| Feature | MDI Rank | MDI Value | Permutation Rank | Permutation Value |
|---|---|---|---|---|
| num_support_calls | 1 | 0.262 | 1 | 0.189 |
| monthly_charges | 2 | 0.220 | 4 | 0.042 |
| tenure | 3 | 0.181 | 3 | 0.042 |
| total_charges | 4 | 0.170 | 5 | 0.009 |
| contract_months | 5 | 0.108 | 2 | 0.104 |
| has_partner | 6 | 0.021 | 6 | 0.003 |
| has_dependents | 7 | 0.020 | 7 | -0.006 |
| senior_citizen | 8 | 0.018 | 8 | -0.014 |
 
### Analysis
 
**Where the two methods agree:**
`num_support_calls` is the undisputed top feature in both rankings — MDI (0.262) and
permutation (0.189) both confirm it as the strongest single churn signal. The bottom
three features (`has_partner`, `has_dependents`, `senior_citizen`) are consistently
low or negative in both methods, confirming they contribute little to real predictive
power. `has_dependents` and `senior_citizen` have negative permutation importance,
meaning shuffling them slightly *improves* AP — they are adding noise, not signal.
 
**The biggest disagreement — `contract_months`:**
MDI ranks `contract_months` 5th (0.108) while permutation jumps it to 2nd (0.104).
This is the classic MDI bias: MDI measures how often a feature is used across all
nodes in the forest and how much impurity it reduces. `contract_months` is a
low-cardinality feature (essentially 3 discrete values: 1, 12, 24 months) — the
tree can only split on it in a limited number of ways, so it appears in fewer nodes
and MDI undervalues it. Permutation importance bypasses this entirely — it directly
asks "if I shuffle this feature on the test set, how much does AP drop?" The answer
is 0.104, nearly as large as `num_support_calls` (0.189), revealing that
`contract_months` is far more important for real predictions than MDI suggested.
 
**The opposite bias — `monthly_charges` and `total_charges`:**
MDI ranks them 2nd (0.220) and 4th (0.170) respectively, while permutation drops
them to 4th (0.042) and 5th (0.009). Both are continuous features with many possible
split points — the tree uses them at many nodes across all 100 trees, accumulating
high MDI artificially. But when shuffled on the test set, the actual drop in AP is
small. This is the high-cardinality inflation MDI is known for: continuous features
get inflated importance because they offer more splitting opportunities, not because
they carry proportionally more signal.
 
**Practical implication:**
If Petra Telecom wants to build a simplified model or collect fewer features, they
should trust permutation importance over MDI. MDI would suggest dropping
`contract_months` and keeping `monthly_charges` and `total_charges` — but permutation
importance reveals the opposite: `contract_months` is the second most important
feature, while `total_charges` barely matters and `has_dependents`/`senior_citizen`
are actively harmful. A minimal reliable model should keep `num_support_calls`,
`contract_months`, and `tenure`, and could safely drop `total_charges`,
`has_dependents`, and `senior_citizen`.
 
---
 
## Tier 3 — Custom Voting Ensemble
 
### Implementation
The `CustomVotingEnsemble` class follows sklearn conventions with `.fit()`,
`.predict()`, and `.predict_proba()` methods. Key design decisions:
 
- **Majority voting** for `predict()` — a sample is predicted positive if at least
  half the classifiers vote positive
- **Probability averaging** for `predict_proba()` — averages predicted probabilities
  across all classifiers, aligned by `.classes_` to handle potential class ordering
  differences
- **LR wrapped in a Pipeline** — so all three classifiers consume the same raw X,
  with StandardScaler applied internally for LR only. This is the correct sklearn
  convention for mixed-preprocessing ensembles.
### Constituent Models
- Logistic Regression (Week A baseline, via Pipeline with StandardScaler)
- Decision Tree (`max_depth=5`, `class_weight='balanced'`)
- Random Forest (`n_estimators=100`, `max_depth=10`, `class_weight='balanced'`)
### Classification Reports
 
**Logistic Regression | PR-AUC: 0.392**
```
              precision    recall  f1-score   support
           0       0.85      0.98      0.91       753
           1       0.59      0.12      0.19       147
    accuracy                           0.84       900
   macro avg       0.72      0.55      0.55       900
weighted avg       0.81      0.84      0.80       900
```
 
**Decision Tree (balanced) | PR-AUC: 0.403**
```
              precision    recall  f1-score   support
           0       0.93      0.71      0.80       753
           1       0.33      0.73      0.45       147
    accuracy                           0.71       900
   macro avg       0.63      0.72      0.63       900
weighted avg       0.83      0.71      0.75       900
```
 
**Random Forest (balanced) | PR-AUC: 0.419**
```
              precision    recall  f1-score   support
           0       0.88      0.86      0.87       753
           1       0.36      0.41      0.38       147
    accuracy                           0.78       900
   macro avg       0.62      0.63      0.62       900
weighted avg       0.80      0.78      0.79       900
```
 
**Custom Ensemble | PR-AUC: 0.448**
```
              precision    recall  f1-score   support
           0       0.88      0.86      0.87       753
           1       0.36      0.41      0.38       147
    accuracy                           0.79       900
   macro avg       0.62      0.63      0.63       900
weighted avg       0.80      0.79      0.79       900
```
 
### Summary Table
 
| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.59 | 0.12 | 0.19 | 0.392 |
| Decision Tree (balanced) | 0.33 | 0.73 | 0.45 | 0.403 |
| Random Forest (balanced) | 0.36 | 0.41 | 0.38 | 0.419 |
| **Custom Ensemble** | **0.36** | **0.41** | **0.38** | **0.448** |
 
### Analysis
 
**Does the ensemble outperform the best individual model?**
 
It depends on the metric. For **PR-AUC** the ensemble is the clear winner at 0.448 —
beating every individual model including the best single model (RF balanced at 0.419).
This is the ensemble doing exactly what it should: averaging three diverse probability
estimates produces a more reliable ranking of customers by churn risk than any single
model alone. The LR brings high-precision conservative estimates, the DT brings
aggressive high-recall predictions, and the RF sits in the middle — their averaged
probabilities cancel out individual errors and produce a smoother, better-calibrated
ranking across all thresholds.
 
For **F1 and recall**, the ensemble (F1=0.38, recall=0.41) does not beat the Decision
Tree (F1=0.45, recall=0.73). The DT's aggressive positive predictions get outvoted
in majority voting — when the DT votes "churn" but LR and RF both vote "no churn",
the majority overrules it. The ensemble trades the DT's high raw recall for more
balanced and reliable probability estimates, which is why PR-AUC improves while F1
stays flat.
 
**Why does PR-AUC improve while F1 doesn't?**
 
PR-AUC is threshold-independent — it rewards better probability rankings across all
thresholds. Averaging three diverse probability estimates produces a better-calibrated
ranking, so PR-AUC improves from 0.419 (best individual) to 0.448. F1 is evaluated
at a fixed 0.5 threshold — at that threshold, the ensemble's averaged probabilities
closely mirror the RF (the most balanced and dominant individual model), so F1 barely
changes. This is fully consistent with the Lab 5B core lesson: threshold-independent
metrics like PR-AUC tell a more complete story than single-threshold metrics like F1.
 
**When would you expect an ensemble to outperform individual models?**
 
Ensembles gain most when constituent models are **diverse and make different errors
on different samples**. Here the three models are highly complementary in their
error profiles — LR is high-precision/low-recall, DT is low-precision/high-recall,
RF is balanced — so their errors partially cancel in the averaged probabilities,
explaining the PR-AUC gain. The ensemble advantage would be more pronounced on a
larger or noisier dataset where no single model dominates, or when combining models
trained on different feature subsets or with fundamentally different learning
algorithms. On this dataset the RF is already quite strong, so the marginal gain
from ensembling is real but modest.