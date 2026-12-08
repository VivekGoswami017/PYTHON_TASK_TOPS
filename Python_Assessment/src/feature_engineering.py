"""
Section B - Task 4: Feature Engineering & StandardScaler Normalization
--------------------------------------------------------------------
Creates clinically motivated derived features — including 'Age-adjusted Max
Heart Rate' (chronotropic competence ratio = thalach / (220 - age)) and
heart rate deficit — applies StandardScaler normalization to numerical
features, and exports both the cleaned clinical CSV and the ML-ready scaled
feature dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_ingestion import CATEGORICAL_COLUMNS


BASE_NUMERICAL_COLS: List[str] = [
    "age",
    "trestbps",
    "chol_iqr_capped",
    "thalach_iqr_capped",
    "oldpeak",
]

DERIVED_NUMERICAL_COLS: List[str] = [
    "age_adjusted_max_hr",
    "hr_deficit",
    "chol_age_ratio",
    "bp_chol_index",
]


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived clinical indicators from pre-processed patient attributes.

    Derived Features
    ----------------
    - predicted_max_hr : Fox formula (220 - age)
    - age_adjusted_max_hr : Ratio of achieved thalach to predicted_max_hr
      (chronotropic competence index; lower values signal cardiac limitation)
    - hr_deficit : (220 - age) - thalach (beats below age-expected peak)
    - chol_age_ratio : chol_iqr_capped / age
    - bp_chol_index : (trestbps * chol_iqr_capped) / 1000.0
    """
    df_eng = df.copy()

    chol_col = "chol_iqr_capped" if "chol_iqr_capped" in df_eng.columns else "chol"
    thalach_col = "thalach_iqr_capped" if "thalach_iqr_capped" in df_eng.columns else "thalach"

    predicted_max_hr = (220.0 - df_eng["age"].astype("float64")).clip(lower=100.0)
    df_eng["predicted_max_hr"] = predicted_max_hr.round(2)
    df_eng["age_adjusted_max_hr"] = (df_eng[thalach_col].astype("float64") / predicted_max_hr).round(4)
    df_eng["hr_deficit"] = (predicted_max_hr - df_eng[thalach_col].astype("float64")).round(2)
    df_eng["chol_age_ratio"] = (df_eng[chol_col].astype("float64") / df_eng["age"].astype("float64")).round(4)
    df_eng["bp_chol_index"] = (
        (df_eng["trestbps"].astype("float64") * df_eng[chol_col].astype("float64")) / 1000.0
    ).round(3)

    return df_eng


def scale_and_encode_features(
    df_eng: pd.DataFrame,
) -> Tuple[pd.DataFrame, StandardScaler, Dict[str, Dict[str, float]]]:
    """
    Standardize numerical features with StandardScaler and one-hot encode
    categorical features for downstream machine learning models.
    """
    num_cols_to_scale = [c for c in BASE_NUMERICAL_COLS + DERIVED_NUMERICAL_COLS if c in df_eng.columns]

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df_eng[num_cols_to_scale])
    df_scaled_num = pd.DataFrame(
        scaled_values,
        columns=[f"{col}_z" for col in num_cols_to_scale],
        index=df_eng.index,
    )

    # One-hot encode categorical predictors (drop_first=True avoids dummy trap)
    cat_df = df_eng[CATEGORICAL_COLUMNS].copy()
    for col in CATEGORICAL_COLUMNS:
        cat_df[col] = cat_df[col].astype("int64").astype("category")
    df_encoded_cat = pd.get_dummies(cat_df, prefix=CATEGORICAL_COLUMNS, drop_first=True, dtype=int)

    df_ml = pd.concat([df_scaled_num, df_encoded_cat, df_eng[["target"]]], axis=1)

    scaler_stats = {
        col: {
            "mean": round(float(mean_val), 4),
            "std": round(float(std_val), 4),
            "z_mean_check": round(float(df_scaled_num[f"{col}_z"].mean()), 6),
            "z_std_check": round(float(df_scaled_num[f"{col}_z"].std(ddof=0)), 6),
        }
        for col, mean_val, std_val in zip(num_cols_to_scale, scaler.mean_, scaler.scale_)
    }
    return df_ml, scaler, scaler_stats


def run_feature_engineering(
    df_outlier_handled: pd.DataFrame,
    project_root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Execute feature engineering, scaling, and export cleaned & scaled CSVs."""
    data_dir = project_root / "data"
    cleaned_csv = data_dir / "heart_disease_cleaned.csv"
    scaled_csv = data_dir / "heart_disease_scaled_engineered.csv"

    df_cleaned = engineer_clinical_features(df_outlier_handled)
    df_ml, _, scaler_stats = scale_and_encode_features(df_cleaned)

    df_cleaned.to_csv(cleaned_csv, index=False)
    df_ml.to_csv(scaled_csv, index=False)

    # Compare target correlation before and after derived feature creation
    signal_comparison = {}
    for col in ["age", "thalach", "thalach_iqr_capped", "age_adjusted_max_hr", "hr_deficit", "chol", "chol_age_ratio", "bp_chol_index"]:
        if col in df_cleaned.columns:
            signal_comparison[col] = round(float(df_cleaned[col].astype(float).corr(df_cleaned["target"])), 4)

    summary = {
        "cleaned_csv_path": str(cleaned_csv),
        "scaled_csv_path": str(scaled_csv),
        "cleaned_shape": df_cleaned.shape,
        "ml_matrix_shape": df_ml.shape,
        "scaler_stats": scaler_stats,
        "target_correlations": signal_comparison,
    }
    return df_cleaned, df_ml, summary


if __name__ == "__main__":
    from src.outlier_detection import analyze_and_handle_outliers

    root = Path(__file__).resolve().parents[1]
    df_in = pd.read_pickle(root / "data" / "heart_disease_ingested.pkl")
    df_out, _ = analyze_and_handle_outliers(df_in)
    df_clean, df_ml_ready, feat_summary = run_feature_engineering(df_out, root)

    print("\n=== Feature Engineering & StandardScaler Summary ===")
    print(f"Cleaned CSV shape: {feat_summary['cleaned_shape']} -> {feat_summary['cleaned_csv_path']}")
    print(f"ML Scaled Matrix shape: {feat_summary['ml_matrix_shape']} -> {feat_summary['scaled_csv_path']}")
    print("\nTarget Correlation Comparison (Raw vs. Derived Signals):")
    for k, v in feat_summary["target_correlations"].items():
        print(f"  {k:24s}: r = {v:+.4f}")
    print("\nStandardScaler Verification (mean ~ 0, std ~ 1):")
    for col, st in feat_summary["scaler_stats"].items():
        print(f"  {col:22s}: raw_mean={st['mean']:.2f}, raw_std={st['std']:.2f}, z_mean={st['z_mean_check']:.4f}, z_std={st['z_std_check']:.4f}")
