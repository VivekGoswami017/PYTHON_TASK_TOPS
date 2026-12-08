"""
End-to-End Orchestrator for Section B & Section C
-------------------------------------------------
Runs:
  1. Section B.1: Automated data ingestion & categorical type-casting
  2. Section B.2: IQR outlier detection & boxplot visualization
  3. Section B.3: Multivariate heatmap & Feature-Target interaction matrix
  4. Section B.4: Feature engineering (Age-adjusted Max HR) & StandardScaler
  5. Section C:   Cardiac Risk Stratification & Rules vs. ML Comparison
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.clinical_decision_support import run_clinical_decision_support
from src.data_ingestion import run_ingestion_pipeline
from src.feature_engineering import run_feature_engineering
from src.multivariate_analysis import (
    compute_multivariate_insights,
    export_interaction_matrix_deliverables,
    plot_correlation_heatmap,
    plot_feature_target_matrix,
)
from src.outlier_detection import analyze_and_handle_outliers, plot_iqr_boxplots


def main() -> None:
    root = Path(__file__).resolve().parent
    outputs_dir = root / "outputs"
    figures_dir = outputs_dir / "figures"

    # Section B.1
    df_ingested, ingestion_audit = run_ingestion_pipeline(root)

    # Section B.2
    df_outlier_handled, outlier_report = analyze_and_handle_outliers(df_ingested)
    plot_iqr_boxplots(
        df_outlier_handled,
        outlier_report,
        figures_dir / "iqr_boxplots_chol_thalach.png",
    )

    # Section B.3 & Feature-Target Interaction Matrix
    mv_insights = compute_multivariate_insights(df_ingested)
    plot_correlation_heatmap(
        mv_insights["pearson_corr"],
        figures_dir / "correlation_heatmap.png",
    )
    plot_feature_target_matrix(
        mv_insights["interaction_matrix"],
        figures_dir / "feature_target_interaction_matrix.png",
    )
    export_interaction_matrix_deliverables(mv_insights, outputs_dir)

    # Section B.4
    df_cleaned, df_ml, feat_summary = run_feature_engineering(df_outlier_handled, root)

    # Section C
    cds_summary = run_clinical_decision_support(df_cleaned, outputs_dir)

    print("\n============================================================")
    print("  FULL ASSESSMENT PIPELINE COMPLETED SUCCESSFULLY")
    print("============================================================")
    print(f"Ingested Shape          : {ingestion_audit['final_rows']} x {ingestion_audit['final_cols']}")
    print(f"Cleaned CSV             : {feat_summary['cleaned_csv_path']}")
    print(f"Scaled ML CSV           : {feat_summary['scaled_csv_path']}")
    print(f"Best Predictive Model   : {cds_summary['best_model_name']}")
    print("\nHeld-Out Test Evaluation (n = {}):".format(cds_summary["test_size"]))
    print(pd.DataFrame(cds_summary["metrics_table"]).to_string(index=False))


if __name__ == "__main__":
    main()
