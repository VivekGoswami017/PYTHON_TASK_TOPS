"""
Build and execute `notebooks/Cardiac_Risk_EDA_and_Modeling.ipynb`.

Executes every code cell sequentially in a fresh Python namespace, captures
stdout and inline matplotlib PNG figures as nbformat v4.5 cell outputs, and
writes a self-contained, pre-executed Jupyter Notebook.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def md_cell(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip().splitlines()],
    }


def code_cell(code: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "id": uuid.uuid4().hex[:8],
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip().splitlines()],
    }


def execute_cells(cells: List[Dict[str, Any]], project_root: Path) -> List[Dict[str, Any]]:
    """Execute code cells in order and attach genuine stdout and PNG figure outputs."""
    os.chdir(project_root)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    namespace: Dict[str, Any] = {"__name__": "__main__"}
    exec_counter = 1

    for cell in cells:
        if cell["cell_type"] != "code":
            continue

        code_src = "".join(cell["source"])
        stdout_buf = io.StringIO()
        outputs: List[Dict[str, Any]] = []

        plt.close("all")
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(code_src, f"<cell-{exec_counter}>", "exec"), namespace)

        text_out = stdout_buf.getvalue()
        if text_out:
            outputs.append(
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in text_out.rstrip().splitlines()],
                }
            )

        # Capture any open matplotlib figures produced by this cell
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            png_buf = io.BytesIO()
            fig.savefig(png_buf, format="png", dpi=150, bbox_inches="tight")
            png_b64 = base64.b64encode(png_buf.getvalue()).decode("ascii")
            outputs.append(
                {
                    "output_type": "display_data",
                    "data": {
                        "image/png": png_b64,
                        "text/plain": ["<Figure size rendered inline>"],
                    },
                    "metadata": {},
                }
            )
        plt.close("all")

        cell["execution_count"] = exec_counter
        cell["outputs"] = outputs
        exec_counter += 1

    return cells


def build_notebook_cells() -> List[Dict[str, Any]]:
    return [
        md_cell(
            """# Cardiac Risk Stratification and Clinical Decision Support System
**Theme:** Healthcare Predictive Analytics Foundations  
**Dataset:** UCI Heart Disease Dataset (Cleveland Cohort — [Kaggle Mirror](https://www.kaggle.com/datasets/ronitf/heart-disease-uci))  

This notebook documents the full end-to-end exploratory data analysis (EDA), data quality governance, outlier analysis, multivariate interaction study, clinical feature engineering, and empirical comparison between **Data Science Predictive Modeling** and **Static Rule-Based Systems**."""
        ),
        md_cell(
            """## 1. Environment Setup & Automated Data Ingestion (Section B.1)
We load the UCI Cleveland Heart Disease dataset via `src.data_ingestion.run_ingestion_pipeline`, verify schema integrity, impute missing markers (`?` in `ca` and `thal`), binarize the `target` diagnosis (`0 = No Heart Disease`, `1 = Heart Disease Present`), and explicitly type-cast clinical categorical columns (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) to Pandas `category` dtype."""
        ),
        code_cell(
            """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_ingestion import run_ingestion_pipeline, CATEGORICAL_COLUMNS, NUMERICAL_COLUMNS
from src.outlier_detection import analyze_and_handle_outliers
from src.multivariate_analysis import compute_multivariate_insights
from src.feature_engineering import run_feature_engineering
from src.clinical_decision_support import run_clinical_decision_support

sns.set_theme(style="whitegrid", context="notebook")
PROJECT_ROOT = Path(".").resolve()

df_ingested, ingestion_audit = run_ingestion_pipeline(PROJECT_ROOT)
print(f"Dataset shape: {df_ingested.shape[0]} rows x {df_ingested.shape[1]} columns")
print("Missing values before imputation:", ingestion_audit["missing_before_imputation"])
print("Duplicates removed:", ingestion_audit["duplicates_removed"])
print("Target distribution:", ingestion_audit["target_distribution"])
print("\\nVerified dtypes after categorical type-casting:")
print(df_ingested.dtypes)"""
        ),
        code_cell(
            """print("First 5 patient records:")
print(df_ingested.head().to_string())
print("\\nSummary statistics (numerical features):")
print(df_ingested[NUMERICAL_COLUMNS].describe().round(2).to_string())"""
        ),
        md_cell(
            """## 2. Exploratory Data Analysis: Target Prevalence & Clinical Distributions
Before modeling, we examine class balance (`target`) and clinical distributions across chest pain type (`cp`), sex (`sex`), and resting/exercise physiology."""
        ),
        code_cell(
            """fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

target_counts = df_ingested["target"].value_counts().sort_index()
axes[0].bar(["No Disease (0)", "Heart Disease (1)"], target_counts.values, color=["#4c72b0", "#c44e52"], edgecolor="#333333")
for idx, val in enumerate(target_counts.values):
    axes[0].text(idx, val + 3, f"{val} ({100*val/len(df_ingested):.1f}%)", ha="center", fontweight="bold")
axes[0].set_ylim(0, 190)
axes[0].set_title("Heart Disease Target Distribution", fontweight="bold")
axes[0].set_ylabel("Patient Count")

cp_rate = df_ingested.groupby("cp", observed=False)["target"].mean() * 100
cp_labels = ["1: Typical", "2: Atypical", "3: Non-Anginal", "4: Asymptomatic"]
axes[1].bar(cp_labels, cp_rate.values, color="#2b5c8f", edgecolor="#333333")
for idx, val in enumerate(cp_rate.values):
    axes[1].text(idx, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")
axes[1].set_ylim(0, 90)
axes[1].set_title("Disease Prevalence by Chest Pain Type (cp)", fontweight="bold")
axes[1].set_ylabel("Heart Disease Rate (%)")
axes[1].tick_params(axis="x", rotation=15)

sns.histplot(data=df_ingested, x="age", hue="target", kde=True, bins=16, palette={0: "#4c72b0", 1: "#c44e52"}, ax=axes[2])
axes[2].set_title("Age Distribution by Heart Disease Status", fontweight="bold")
axes[2].set_xlabel("Age (years)")

plt.tight_layout()"""
        ),
        md_cell(
            """## 3. Comprehensive IQR Outlier Detection & Boxplots (Section B.2)
Using Tukey's Interquartile Range (IQR) fences ($[Q_1 - 1.5 \\cdot \\text{IQR},\\; Q_3 + 1.5 \\cdot \\text{IQR}]$), we audit `'chol'` (serum cholesterol) and `'thalach'` (maximum heart rate achieved). Extreme clinical measurements are flagged (`*_is_outlier`) and winsorized (`*_iqr_capped`) while preserving patient records."""
        ),
        code_cell(
            """df_outlier_handled, outlier_report = analyze_and_handle_outliers(df_ingested)

for col, stats in outlier_report.items():
    print(f"=== {col.upper()} ===")
    print(f"  Q1={stats['q1']:.2f}, Median={stats['median']:.2f}, Q3={stats['q3']:.2f}, IQR={stats['iqr']:.2f}")
    print(f"  Lower Fence={stats['lower_bound']:.2f}, Upper Fence={stats['upper_bound']:.2f}")
    print(f"  Outliers={stats['outlier_count']} ({stats['outlier_pct']}%) | Values={stats['outlier_values']}")

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
configs = [("chol", "Serum Cholesterol (mg/dL)", "#2b5c8f"), ("thalach", "Max Heart Rate Achieved (bpm)", "#c44e52")]
for r, (col, label, color) in enumerate(configs):
    st = outlier_report[col]
    sns.boxplot(x=df_outlier_handled[col], ax=axes[r, 0], color=color, width=0.45,
                flierprops={"marker": "o", "markerfacecolor": "#d62728", "markersize": 7})
    axes[r, 0].axvline(st["lower_bound"], color="#1f77b4", linestyle="--", label=f"Lower: {st['lower_bound']:.1f}")
    axes[r, 0].axvline(st["upper_bound"], color="#d62728", linestyle="--", label=f"Upper: {st['upper_bound']:.1f}")
    axes[r, 0].set_title(f"{label} — IQR Boxplot (Outliers={st['outlier_count']})", fontweight="bold")
    axes[r, 0].legend(loc="upper right", fontsize=8.5)

    plot_df = df_outlier_handled.assign(Diagnosis=df_outlier_handled["target"].map({0: "No Disease (0)", 1: "Heart Disease (1)"}))
    sns.boxplot(data=plot_df, x="Diagnosis", y=col, hue="Diagnosis",
                palette={"No Disease (0)": "#4c72b0", "Heart Disease (1)": "#dd8452"}, legend=False, ax=axes[r, 1], width=0.5)
    axes[r, 1].set_title(f"{label} by Diagnosis", fontweight="bold")
    axes[r, 1].set_xlabel("")

plt.tight_layout()"""
        ),
        md_cell(
            """## 4. Multivariate Correlation Heatmap & Feature-Target Interaction Matrix (Section B.3 & Section C)
We compute Pearson $r$, Spearman $\\rho$, Mutual Information, $p$-values, and Variance Inflation Factors (VIF) across all 13 clinical predictors and the `target` label."""
        ),
        code_cell(
            """mv_insights = compute_multivariate_insights(df_ingested)
print("Feature-Target Interaction Matrix (Ranked by |Pearson r|):")
print(mv_insights["interaction_matrix"].to_string(index=False))
print("\\nTop Inter-Feature Correlations (|r| >= 0.25):")
print(mv_insights["collinear_pairs"].head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 9))
corr = mv_insights["pearson_corr"]
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, vmin=-0.6, vmax=0.6, linewidths=0.5, ax=ax)
ax.set_title("Multivariate Correlation Heatmap — Clinical Features & Heart Disease Target", fontsize=13, fontweight="bold")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()"""
        ),
        code_cell(
            """imat = mv_insights["interaction_matrix"]
plot_imat = imat.set_index("feature")[["pearson_r_target", "spearman_rho_target", "mutual_info"]]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), gridspec_kw={"width_ratios": [1.1, 1.0]})
sns.heatmap(plot_imat, annot=True, fmt=".3f", cmap="coolwarm", center=0.0, linewidths=0.6, ax=axes[0])
axes[0].set_title("Feature-Target Interaction Matrix", fontweight="bold")

ordered = imat.sort_values("pearson_r_target", ascending=True)
colors = ["#c44e52" if v > 0 else "#4c72b0" for v in ordered["pearson_r_target"]]
axes[1].barh(ordered["feature"], ordered["pearson_r_target"], color=colors, edgecolor="#333333", linewidth=0.5)
axes[1].axvline(0, color="black", linewidth=0.9)
axes[1].set_title("Signed Pearson Correlation with Target", fontweight="bold")
axes[1].set_xlim(-0.55, 0.62)
for i, v in enumerate(ordered["pearson_r_target"]):
    axes[1].text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
plt.tight_layout()"""
        ),
        md_cell(
            """## 5. Feature Engineering & StandardScaler Normalization (Section B.4)
We derive clinically motivated features:
- `age_adjusted_max_hr` = `thalach / (220 - age)` (chronotropic competence ratio)
- `hr_deficit` = `(220 - age) - thalach`
- `chol_age_ratio` = `chol_iqr_capped / age`
- `bp_chol_index` = `(trestbps * chol_iqr_capped) / 1000.0`

We then standardize numerical features via `StandardScaler` ($z = (x - \\mu)/\\sigma$) and export the cleaned and ML-ready CSV deliverables."""
        ),
        code_cell(
            """df_cleaned, df_ml, feat_summary = run_feature_engineering(df_outlier_handled, PROJECT_ROOT)
print("Cleaned CSV shape:", feat_summary["cleaned_shape"])
print("ML Scaled CSV shape:", feat_summary["ml_matrix_shape"])
print("\\nTarget Correlations (Raw vs. Engineered):")
for k, v in feat_summary["target_correlations"].items():
    print(f"  {k:22s}: r = {v:+.4f}")
print("\\nStandardScaler Verification (post-scaling mean and std):")
for col, st in feat_summary["scaler_stats"].items():
    print(f"  {col:22s}: raw_mean={st['mean']:7.2f}, raw_std={st['std']:6.2f}, z_mean={st['z_mean_check']:+.4f}, z_std={st['z_std_check']:.4f}")"""
        ),
        md_cell(
            """## 6. Section C: Cardiac Risk Stratification & Predictive Modeling vs. Static Rules
We evaluate three **Static Rule-Based Systems** (`Chol > 240`, `Chol > 240 OR BP > 140`, and `Multi-Factor Heuristic >= 2 flags`) against three **Data-Driven Predictive Models** (`Logistic Regression`, `Random Forest`, `Gradient Boosting`) using an 80/20 stratified holdout test split ($n=61$) and 5-fold stratified cross-validation."""
        ),
        code_cell(
            """cds_summary = run_clinical_decision_support(df_cleaned, PROJECT_ROOT / "outputs")
metrics_df = pd.DataFrame(cds_summary["metrics_table"])
strat_df = pd.DataFrame(cds_summary["risk_stratification"])

print("Held-Out Test Evaluation (n = {}):".format(cds_summary["test_size"]))
print(metrics_df.to_string(index=False))
print("\\n5-Fold Stratified Cross-Validation (Training Cohort, n = {}):".format(cds_summary["train_size"]))
print(pd.DataFrame(cds_summary["cv_summary"]).T.to_string())
print("\\nCardiac Risk Stratification Tiers ({}):".format(cds_summary["best_model_name"]))
print(strat_df.to_string(index=False))"""
        ),
        code_cell(
            """# Display the generated ROC and Risk Stratification visual summaries inline
from matplotlib import image as mpimg

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].imshow(mpimg.imread(PROJECT_ROOT / "outputs" / "figures" / "roc_curves_comparison.png"))
axes[0].axis("off")
axes[1].imshow(mpimg.imread(PROJECT_ROOT / "outputs" / "figures" / "risk_stratification_summary.png"))
axes[1].axis("off")
plt.tight_layout()"""
        ),
    ]


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    nb_path = project_root / "notebooks" / "Cardiac_Risk_EDA_and_Modeling.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)

    cells = execute_cells(build_notebook_cells(), project_root)
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            },
        },
        "cells": cells,
    }
    nb_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    print(f"Executed and wrote notebook -> {nb_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
