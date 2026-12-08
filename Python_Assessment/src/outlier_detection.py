"""
Section B - Task 2: IQR Outlier Detection and Boxplot Visualization
-----------------------------------------------------------------
Performs comprehensive Interquartile Range (IQR) outlier detection on
serum cholesterol ('chol') and maximum heart rate achieved ('thalach'),
documents statistical bounds and flagged clinical records, applies
clinical winsorization (IQR capping) alongside boolean flags, and generates
diagnostic Boxplots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


TARGET_OUTLIER_COLS: List[str] = ["chol", "thalach"]


def compute_iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> Dict[str, float]:
    """Compute Q1, Median, Q3, IQR, and lower/upper Tukey fences for a series."""
    q1 = float(series.quantile(0.25))
    median = float(series.quantile(0.50))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr
    return {
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "min": float(series.min()),
        "max": float(series.max()),
    }


def analyze_and_handle_outliers(
    df: pd.DataFrame,
    columns: List[str] = TARGET_OUTLIER_COLS,
    multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    """
    Detect IQR outliers for target clinical columns, flag them, and create
    winsorized (IQR-capped) columns while preserving raw measurements.
    """
    df_out = df.copy()
    report: Dict[str, Dict[str, object]] = {}

    for col in columns:
        stats = compute_iqr_bounds(df_out[col], multiplier=multiplier)
        lower_mask = df_out[col] < stats["lower_bound"]
        upper_mask = df_out[col] > stats["upper_bound"]
        outlier_mask = lower_mask | upper_mask

        outlier_rows = df_out.loc[outlier_mask, ["age", "sex", col, "target"]].copy()
        outlier_values = df_out.loc[outlier_mask, col].tolist()

        # Flag outliers and add winsorized variant so predictive models aren't skewed
        # while retaining patient rows for clinical completeness.
        df_out[f"{col}_is_outlier"] = outlier_mask.astype("int64")
        df_out[f"{col}_iqr_capped"] = df_out[col].clip(
            lower=stats["lower_bound"],
            upper=stats["upper_bound"],
        )

        report[col] = {
            **stats,
            "outlier_count": int(outlier_mask.sum()),
            "lower_outlier_count": int(lower_mask.sum()),
            "upper_outlier_count": int(upper_mask.sum()),
            "outlier_pct": round(100.0 * float(outlier_mask.mean()), 2),
            "outlier_values": outlier_values,
            "outlier_records": outlier_rows.to_dict(orient="records"),
        }

    return df_out, report


def plot_iqr_boxplots(
    df_with_outliers: pd.DataFrame,
    outlier_report: Dict[str, Dict[str, object]],
    output_path: Path,
) -> None:
    """
    Render a 2x2 diagnostic figure showing raw vs. IQR-capped boxplots and
    disease-stratified distributions for 'chol' and 'thalach'.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "IQR Outlier Detection & Clinical Stratification: Cholesterol ('chol') & Max Heart Rate ('thalach')",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    configs = [
        ("chol", "Serum Cholesterol (mg/dL)", "#2b5c8f"),
        ("thalach", "Max Heart Rate Achieved (bpm)", "#c44e52"),
    ]

    for row_idx, (col, label, color) in enumerate(configs):
        stats = outlier_report[col]
        # Left panel: Overall raw distribution + IQR fences annotated
        ax_left = axes[row_idx, 0]
        sns.boxplot(
            x=df_with_outliers[col],
            ax=ax_left,
            color=color,
            width=0.45,
            flierprops={"marker": "o", "markerfacecolor": "#d62728", "markersize": 7, "alpha": 0.85},
        )
        ax_left.axvline(stats["lower_bound"], color="#1f77b4", linestyle="--", linewidth=1.4,
                        label=f"Lower Fence: {stats['lower_bound']:.1f}")
        ax_left.axvline(stats["upper_bound"], color="#d62728", linestyle="--", linewidth=1.4,
                        label=f"Upper Fence: {stats['upper_bound']:.1f}")
        ax_left.set_title(
            f"{label} — Raw Boxplot (IQR = {stats['iqr']:.1f}, Outliers = {stats['outlier_count']})",
            fontsize=11,
            fontweight="semibold",
        )
        ax_left.set_xlabel(label)
        ax_left.legend(loc="upper right", fontsize=8.5, frameon=True)

        # Right panel: Stratified by target (0 = No Disease, 1 = Heart Disease)
        ax_right = axes[row_idx, 1]
        plot_df = df_with_outliers.copy()
        plot_df["Diagnosis"] = plot_df["target"].map({0: "No Disease (0)", 1: "Heart Disease (1)"})
        sns.boxplot(
            data=plot_df,
            x="Diagnosis",
            y=col,
            hue="Diagnosis",
            palette={"No Disease (0)": "#4c72b0", "Heart Disease (1)": "#dd8452"},
            legend=False,
            ax=ax_right,
            width=0.5,
        )
        ax_right.axhline(stats["lower_bound"], color="#1f77b4", linestyle=":", linewidth=1.2)
        ax_right.axhline(stats["upper_bound"], color="#d62728", linestyle=":", linewidth=1.2)
        ax_right.set_title(f"{label} by Heart Disease Status", fontsize=11, fontweight="semibold")
        ax_right.set_ylabel(label)
        ax_right.set_xlabel("")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ingested_path = root / "data" / "heart_disease_ingested.pkl"
    df_in = pd.read_pickle(ingested_path)
    df_checked, summary = analyze_and_handle_outliers(df_in)
    fig_path = root / "outputs" / "figures" / "iqr_boxplots_chol_thalach.png"
    plot_iqr_boxplots(df_checked, summary, fig_path)

    print("\n=== IQR Outlier Detection Report ===")
    for col, info in summary.items():
        print(
            f"\n[{col}] Q1={info['q1']:.2f}, Median={info['median']:.2f}, Q3={info['q3']:.2f}, "
            f"IQR={info['iqr']:.2f}, Lower={info['lower_bound']:.2f}, Upper={info['upper_bound']:.2f}"
        )
        print(
            f"  Outliers detected: {info['outlier_count']} ({info['outlier_pct']}%) | "
            f"Values: {info['outlier_values']}"
        )
    print(f"\nSaved boxplot figure to: {fig_path}")
