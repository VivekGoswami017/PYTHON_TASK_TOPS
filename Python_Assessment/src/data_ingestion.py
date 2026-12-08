"""
Section B - Task 1: Automated Data Ingestion Pipeline
---------------------------------------------------
Loads the UCI Heart Disease dataset (downloading from the official UCI ML
Repository if a local CSV is not already present), validates schema, handles
missing markers ('?'), deduplicates records, binarizes the clinical target,
and performs explicit Pandas categorical type-casting for clinical attributes
such as 'sex', 'cp', 'restecg', 'fbs', 'exang', 'slope', 'ca', and 'thal'.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMN_NAMES: List[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

CATEGORICAL_COLUMNS: List[str] = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

NUMERICAL_COLUMNS: List[str] = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CLINICAL_CATEGORY_MAPPINGS: Dict[str, Dict[int, str]] = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {
        1: "Typical Angina",
        2: "Atypical Angina",
        3: "Non-Anginal Pain",
        4: "Asymptomatic",
    },
    "fbs": {0: "FBS <= 120 mg/dL", 1: "FBS > 120 mg/dL"},
    "restecg": {
        0: "Normal",
        1: "ST-T Wave Abnormality",
        2: "Left Ventricular Hypertrophy",
    },
    "exang": {0: "No Exercise Angina", 1: "Exercise Angina"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "thal": {3: "Normal", 6: "Fixed Defect", 7: "Reversible Defect"},
}


def fetch_or_load_raw_data(raw_csv_path: Path) -> pd.DataFrame:
    """
    Load the UCI Heart Disease dataset from disk or download from UCI if absent.

    Parameters
    ----------
    raw_csv_path : Path
        Destination path for caching the raw dataset with standardized headers.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with standardized 14 columns.
    """
    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_csv_path.exists():
        logger.info("Loading cached raw dataset from %s", raw_csv_path)
        df = pd.read_csv(raw_csv_path, na_values=["?"])
    else:
        logger.info("Downloading UCI Cleveland dataset from %s", UCI_CLEVELAND_URL)
        with urllib.request.urlopen(UCI_CLEVELAND_URL, timeout=30) as response:
            raw_text = response.read().decode("utf-8")

        from io import StringIO

        df = pd.read_csv(
            StringIO(raw_text),
            header=None,
            names=COLUMN_NAMES,
            na_values=["?"],
        )
        df.to_csv(raw_csv_path, index=False)
        logger.info("Saved raw dataset snapshot to %s", raw_csv_path)

    missing_cols = set(COLUMN_NAMES) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset schema mismatch; missing columns: {missing_cols}")

    return df[COLUMN_NAMES].copy()


def clean_and_cast_dataset(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Clean missing values, binarize target, deduplicate, and cast categorical dtypes.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw dataset returned by ``fetch_or_load_raw_data``.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, object]]
        Cleaned DataFrame with categorical dtypes and an ingestion audit summary.
    """
    df = df_raw.copy()
    initial_shape = df.shape

    # Coerce numerical representation first before imputation/type-casting
    for col in COLUMN_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_counts = df.isna().sum()
    missing_summary = {col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0}
    logger.info("Missing value counts before imputation: %s", missing_summary)

    # Impute missing values: mode for categorical features, median for numerical
    for col in CATEGORICAL_COLUMNS:
        if df[col].isna().any():
            mode_val = df[col].mode(dropna=True).iloc[0]
            df[col] = df[col].fillna(mode_val)
            logger.info("Imputed categorical '%s' missing values with mode=%s", col, mode_val)

    for col in NUMERICAL_COLUMNS:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info("Imputed numerical '%s' missing values with median=%.2f", col, median_val)

    # Remove exact duplicate patient records if any exist
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info("Dropped %d exact duplicate records.", duplicate_count)

    # Binarize target: UCI Cleveland uses 0 (no disease) and 1-4 (disease presence)
    df["target"] = (df["target"] > 0).astype("int64")

    # Ensure integer codes for categorical columns, then cast to Pandas 'category'
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].round().astype("int64").astype("category")

    # Enforce float64/int64 for numerical features
    for col in ["age", "trestbps", "chol", "thalach"]:
        df[col] = df[col].round().astype("int64")
    df["oldpeak"] = df["oldpeak"].astype("float64")

    audit = {
        "initial_rows": initial_shape[0],
        "initial_cols": initial_shape[1],
        "final_rows": df.shape[0],
        "final_cols": df.shape[1],
        "missing_before_imputation": missing_summary,
        "duplicates_removed": duplicate_count,
        "target_distribution": df["target"].value_counts().sort_index().to_dict(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    return df, audit


def run_ingestion_pipeline(project_root: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Execute the end-to-end automated ingestion pipeline and persist outputs.
    """
    data_dir = project_root / "data"
    raw_path = data_dir / "heart_disease_raw.csv"
    ingested_pkl_path = data_dir / "heart_disease_ingested.pkl"
    base_clean_csv_path = data_dir / "heart_disease_base_cleaned.csv"

    df_raw = fetch_or_load_raw_data(raw_path)
    df_clean, audit = clean_and_cast_dataset(df_raw)

    # Pickle preserves Pandas 'category' dtypes natively; CSV provides universal portability
    df_clean.to_pickle(ingested_pkl_path)
    df_clean.to_csv(base_clean_csv_path, index=False)

    logger.info("Saved ingested DataFrame (with category dtypes) to %s", ingested_pkl_path)
    logger.info("Saved base cleaned CSV to %s", base_clean_csv_path)
    return df_clean, audit


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cleaned_df, ingestion_audit = run_ingestion_pipeline(root)
    print("\n=== Automated Data Ingestion Summary ===")
    print(f"Shape: {cleaned_df.shape[0]} rows x {cleaned_df.shape[1]} columns")
    print("Missing values before imputation:", ingestion_audit["missing_before_imputation"])
    print("Duplicates removed:", ingestion_audit["duplicates_removed"])
    print("Target distribution (0=No Disease, 1=Disease):", ingestion_audit["target_distribution"])
    print("\nColumn Data Types after Type-Casting:")
    print(cleaned_df.dtypes)
