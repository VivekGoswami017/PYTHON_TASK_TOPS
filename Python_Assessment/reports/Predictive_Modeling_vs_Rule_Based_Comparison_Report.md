# Cardiac Risk Stratification and Clinical Decision Support System
## Comparison Report: Data Science Predictive Modeling vs. Static Rule-Based Systems

**Project Title:** Cardiac Risk Stratification and Clinical Decision Support System  
**Domain:** Healthcare Predictive Analytics Foundations  
**Dataset:** UCI Heart Disease Dataset (Cleveland Cohort, $N = 303$, 14 Clinical Attributes)  
**Evaluation Protocol:** 80/20 Stratified Holdout Split ($n_{\text{train}} = 242$, $n_{\text{test}} = 61$; Test Disease Prevalence = 28/61 = 45.90%) + 5-Fold Stratified Cross-Validation  

---

## 1. Executive Summary

Hospital triage and preventative cardiology have historically relied on **static, single-biomarker threshold rules** (for example, flagging patients as high cardiac risk when serum cholesterol exceeds `240 mg/dL`). While easy to memorize and audit, univariate rules ignore complex physiological interactions across symptoms, hemodynamics, exercise stress capacity, and ECG morphology.

In this study, we implemented an end-to-end automated ingestion, IQR outlier audit, multivariate correlation analysis, feature engineering (`age_adjusted_max_hr`, `hr_deficit`, `bp_chol_index`), and predictive modeling framework on the UCI Cleveland Heart Disease cohort ($N = 303$). Benchmarking three **static rule-based baselines** against three **data-driven machine learning models** on an identical held-out test cohort ($n = 61$) demonstrates a decisive clinical advantage for predictive modeling:

- **Single-Biomarker Rule (`Chol > 240 mg/dL`):** Achieved **60.66% accuracy**, **46.43% sensitivity (recall)**, and **0.5958 ROC-AUC**—missing **15 out of 28** true heart disease patients (**53.6% false-negative rate**).
- **Gradient Boosting Classifier:** Achieved **91.80% accuracy**, **96.43% sensitivity (recall)**, **87.88% specificity**, and **0.9621 ROC-AUC**—catching **27 out of 28** true disease patients (only **1** false negative).
- **Logistic Regression:** Achieved the highest overall discrimination (**0.9675 ROC-AUC** on holdout; **0.9036 ± 0.0131 ROC-AUC** across 5-fold stratified CV) with **92.86% sensitivity**, enabling well-calibrated **three-tier cardiac risk stratification** where the High-Risk tier ($P \ge 0.70$) captured a **95.65% observed disease rate**.

Transitioning from reactive threshold alarms to calibrated multivariate risk scoring directly supports proactive preventive intervention and optimal allocation of cardiology diagnostic resources.

---

## 2. Dataset & Feature Engineering Findings

### 2.1 Cohort Integrity & Pre-Processing
- **Raw Cohort:** 303 patient records, 14 clinical attributes (`target`: 164 negative [54.1%], 139 positive [45.9%]), 0 duplicate records.
- **Missing Value Resolution:** Identified 6 missing markers (`'?'`) across `ca` (4 missing) and `thal` (2 missing); imputed via categorical mode (`ca = 0`, `thal = 3`) and explicitly type-cast categorical indicators (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`).
- **IQR Outlier Governance:**
  - `chol` ($Q_1 = 211.0$, $\text{Median} = 241.0$, $Q_3 = 275.0$, $\text{IQR} = 64.0$, Upper Fence = `371.0`): Flagged 5 upper outliers (`[417, 407, 564, 394, 409]`, 1.65% of cohort).
  - `thalach` ($Q_1 = 133.5$, $\text{Median} = 153.0$, $Q_3 = 166.0$, $\text{IQR} = 32.5$, Lower Fence = `84.75`): Flagged 1 lower outlier (`[71]`, 0.33% of cohort).
  - Rather than deleting valid extreme clinical cases, records were flagged and winsorized (`chol_iqr_capped`, `thalach_iqr_capped`) prior to `StandardScaler` normalization.

### 2.2 Why Single-Biomarker Rules Underperform: Multivariate Evidence
The Feature-Target Interaction Matrix explains empirically why a rule built solely around cholesterol fails:
- `chol` exhibits a weak linear correlation with heart disease ($r = +0.0852, p = 0.1391$), whereas non-invasive stress and functional markers carry far stronger diagnostic signal:
  - `thal` (Thalassemia defect): $r = +0.5221$ ($p = 1.39 \times 10^{-22}$)
  - `ca` (Fluoroscopy vessels): $r = +0.4600$ ($p = 2.83 \times 10^{-17}$)
  - `exang` (Exercise-induced angina): $r = +0.4319$ ($p = 3.37 \times 10^{-15}$)
  - `oldpeak` (ST depression): $r = +0.4245$ ($p = 1.10 \times 10^{-14}$)
  - `thalach` (Max heart rate achieved): $r = -0.4172$ ($p = 3.46 \times 10^{-14}$)
  - `cp` (Chest pain type): $r = +0.4144$ ($p = 5.25 \times 10^{-14}$)
- **Derived Signal Value:** Engineered features (`age_adjusted_max_hr` = `thalach / (220 - age)`, `hr_deficit`, `bp_chol_index`) ranked among the top Random Forest predictors (`age_adjusted_max_hr` importance = `0.0634`, ahead of raw `thalach_iqr_capped` at `0.0583` and raw `age` at `0.0437`), while `bp_chol_index` doubled the linear correlation of raw cholesterol with target ($r = +0.1601$ vs. $+0.0852$).

---

## 3. Empirical Benchmark: Static Rule-Based Systems vs. Predictive Models

All six decision systems were evaluated on the exact same held-out test split ($n = 61$; 33 disease-negative, 28 disease-positive).

| Decision System | Approach Type | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC | TP | FN | FP | TN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule 1: `Chol > 240 mg/dL`** | Static Rule-Based | 0.6066 | 0.5909 | 0.4643 | 0.7273 | 0.5200 | 0.5958 | 13 | **15** | 9 | 24 |
| **Rule 2: `Chol > 240 OR BP > 140`** | Static Rule-Based | 0.6066 | 0.5667 | 0.6071 | 0.6061 | 0.5862 | 0.6066 | 17 | **11** | 13 | 20 |
| **Rule 3: Multi-Factor Heuristic ($\ge 2$ flags)** | Static Rule-Based | 0.7541 | 0.6970 | 0.8214 | 0.6970 | 0.7541 | 0.7857 | 23 | 5 | 10 | 23 |
| **Logistic Regression** | Data-Driven ML | 0.8689 | 0.8125 | 0.9286 | 0.8182 | 0.8667 | **0.9675** | 26 | 2 | 6 | 27 |
| **Random Forest** | Data-Driven ML | 0.8689 | 0.8333 | 0.8929 | 0.8485 | 0.8621 | 0.9600 | 25 | 3 | 5 | 28 |
| **Gradient Boosting** | Data-Driven ML | **0.9180** | **0.8710** | **0.9643** | **0.8788** | **0.9153** | 0.9621 | **27** | **1** | **4** | **29** |

### 5-Fold Stratified Cross-Validation Stability (Training Cohort, $n = 242$)
- **Logistic Regression:** Accuracy = `0.8512 ± 0.0090` | Recall = `0.7921` | ROC-AUC = `0.9036 ± 0.0131`
- **Random Forest:** Accuracy = `0.8056 ± 0.0290` | Recall = `0.7466` | ROC-AUC = `0.8831 ± 0.0243`
- **Gradient Boosting:** Accuracy = `0.7976 ± 0.0352` | Recall = `0.7921` | ROC-AUC = `0.8782 ± 0.0195`

---

## 4. Clinical & Architectural Comparison

### 4.1 Sensitivity vs. False-Negative Risk (Patient Safety)
In cardiac screening, **False Negatives (missed disease)** carry severe clinical consequences (delayed diagnosis, acute coronary events).
- **Rule 1 (`Chol > 240`)** failed to detect **53.57% (15/28)** of disease-positive test patients because many coronary patients maintain normal-range cholesterol (`<= 240 mg/dL`) while exhibiting severe ST depression (`oldpeak`), reduced exercise heart rate (`thalach`), or exercise-induced angina (`exang`).
- Even expanding to **Rule 2 (`Chol > 240 OR BP > 140`)** still missed **39.29% (11/28)** of positive cases while generating **13 false positives** (dropping specificity to 60.61%).
- **Gradient Boosting** reduced missed cases to **1 out of 28 (3.57% FNR)** while simultaneously reducing false alarms to only **4 out of 33** healthy patients (87.88% specificity).

### 4.2 Continuous Risk Stratification vs. Binary Cutoff Cliffs
Static rules force a brittle binary decision at an arbitrary boundary (`240` vs. `241` mg/dL). By contrast, calibrated ML models output continuous risk probabilities $P(\text{Disease} \mid X)$, enabling **three-tier clinical triage** (evaluated using the top ROC-AUC model, **Logistic Regression**):

| Risk Stratification Tier | Cohort Count | Cohort Share | Mean Predicted Prob. | Actual Disease Cases | Observed Disease Rate | Recommended Clinical Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Low Risk ($P < 0.30$)** | 24 | 39.34% | 0.0898 | 1 | **4.17%** | Routine primary-care follow-up & annual lifestyle counseling |
| **Moderate Risk ($0.30 \le P < 0.70$)** | 14 | 22.95% | 0.5241 | 5 | **35.71%** | Non-invasive stress imaging, lipid optimization, close monitoring |
| **High Risk ($P \ge 0.70$)** | 23 | 37.70% | 0.9095 | 22 | **95.65%** | Urgent cardiology referral & prioritized diagnostic angiography |

This stratification concentrates **22 of the 28 true positive patients (78.6%)** into the High-Risk tier with a **95.65% positive predictive concentration**, allowing clinicians to intervene proactively rather than waiting for acute cardiac presentation.

### 4.3 Governance, Interpretability & Hybrid Recommendation
| Criterion | Static Rule-Based System | Data-Driven Predictive Model |
| :--- | :--- | :--- |
| **Transparency** | Immediately transparent (`if chol > 240`). | Interpretable via Logistic Regression odds ratios, tree feature importances, and patient-level risk breakdowns. |
| **Multivariate Synthesis** | Poor; brittle when adding $>3$ interacting conditions. | Native; captures subtle cross-feature interactions automatically. |
| **Maintenance & Drift** | Requires manual committee updates for new populations. | Supports scheduled recalibration and cross-validated performance auditing. |
| **Recommended Clinical Deployment** | **Guardrail layer** (hard safety alerts for critical lab extremes, e.g., `chol > 400` or hypertensive crisis). | **Primary Clinical Decision Support (CDS) scoring engine** assisting clinician triage and preventive prioritization. |

---

## 5. Conclusion & Operational Recommendations

1. **Retire Standalone Lipid-Threshold Triage:** Relying on `chol > 240 mg/dL` alone yields near-random discrimination (`AUC = 0.5958`) and misses more than half of active heart disease cases.
2. **Adopt Hybrid Clinical Decision Support:** Deploy **Logistic Regression** (highest cross-validated AUC `0.9036` and holdout AUC `0.9675`, maximum interpretability) or **Gradient Boosting** (highest holdout sensitivity `96.43%` and accuracy `91.80%`) as the primary risk-scoring layer, paired with deterministic clinical safety guardrails for extreme vital/lab outliers.
3. **Integrate Stress & Symptom Signals Early:** Ensure electronic health record (EHR) intake pipelines capture `cp`, `exang`, `oldpeak`, and derived `age_adjusted_max_hr`, as these functional variables drive the majority of predictive gain over resting labs alone.
