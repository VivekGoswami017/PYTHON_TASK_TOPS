# Python For Data Science — Healthcare Predictive Analytics Foundations

**Mini-Project Title:** Cardiac Risk Stratification and Clinical Decision Support System  
**Dataset:** UCI Heart Disease Dataset (Cleveland Cohort, $N = 303$, 14 Clinical Attributes — [Kaggle Reference](https://www.kaggle.com/datasets/ronitf/heart-disease-uci))

---

## Repository Structure

```text
Python_Assessment/
├── README.md
├── Section_A_Concept_Application.md              # Section A: Formal answers (Questions 1–5)
├── run_all.py                                    # End-to-end Section B + Section C orchestrator
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py                         # Section B.1: Automated ingestion & category casting
│   ├── outlier_detection.py                      # Section B.2: IQR outlier audit & boxplots
│   ├── multivariate_analysis.py                  # Section B.3 & C: Heatmaps, VIF & interaction matrix
│   ├── feature_engineering.py                    # Section B.4: Derived features & StandardScaler
│   └── clinical_decision_support.py              # Section C: Predictive modeling vs. static rules
├── scripts/
│   └── build_and_execute_notebook.py             # Generates and executes the .ipynb deliverable
├── data/
│   ├── heart_disease_raw.csv                     # Raw UCI Cleveland snapshot (303 x 14)
│   ├── heart_disease_base_cleaned.csv            # Imputed & standardized base CSV
│   ├── heart_disease_ingested.pkl                # Preserves Pandas 'category' dtypes
│   ├── heart_disease_cleaned.csv                 # Deliverable: Cleaned & pre-processed clinical CSV
│   └── heart_disease_scaled_engineered.csv       # Deliverable: StandardScaler + one-hot ML matrix
├── notebooks/
│   └── Cardiac_Risk_EDA_and_Modeling.ipynb       # Deliverable: Executed EDA & modeling notebook
├── outputs/
│   ├── feature_target_interaction_matrix.csv     # Deliverable: Feature-Target interaction matrix
│   ├── feature_target_interaction_matrix.md      # Deliverable: Formatted interaction & VIF report
│   ├── model_vs_rule_metrics.csv                 # Holdout benchmark table (Rules vs. ML models)
│   ├── risk_stratification_tiers.csv             # 3-tier cardiac risk calibration table
│   ├── test_cohort_risk_scores.csv               # Patient-level risk probabilities & tiers
│   ├── clinical_framework_summary.json           # Complete empirical run summary
│   └── figures/
│       ├── iqr_boxplots_chol_thalach.png
│       ├── correlation_heatmap.png
│       ├── feature_target_interaction_matrix.png
│       ├── model_vs_rule_comparison.png
│       ├── roc_curves_comparison.png
│       └── risk_stratification_summary.png
└── reports/
    └── Predictive_Modeling_vs_Rule_Based_Comparison_Report.md  # Deliverable: Formal comparison report
```

---

## Quick Start

Run the full automated pipeline:

```powershell
python run_all.py
```

Regenerate and execute the Jupyter Notebook:

```powershell
python scripts/build_and_execute_notebook.py
```
