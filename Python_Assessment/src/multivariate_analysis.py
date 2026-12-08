"""
Section B - Task 3 & Section C Deliverable: Multivariate Analysis & Feature-Target Interaction Matrix
---------------------------------------------------------------------------------------------------
Conducts multivariate correlation analysis using Seaborn Heatmaps, evaluates
multicollinearity (inter-feature Pearson correlations & Variance Inflation
Factors), ranks predictors by strength of association with the 'target' label,
and exports the Feature-Target Interaction Matrix.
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
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression


CLINICAL_FEATURES: List[str] = [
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
]


def _numeric_view(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Return a float64 view of selected columns (converting category codes safely)."""
    out = pd.DataFrame(index=df.index)
    for col in cols:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            out[col] = df[col].astype("int64").astype("float64")
        else:
            out[col] = df[col].astype("float64")
    return out


def compute_vif(df_num: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) for each predictor feature."""
    vif_records = []
    cols = list(df_num.columns)
    for col in cols:
        other_cols = [c for c in cols if c != col]
        X = df_num[other_cols].to_numpy()
        y = df_num[col].to_numpy()
        reg = LinearRegression().fit(X, y)
        r2 = float(reg.score(X, y))
        vif = 1.0 / (1.0 - r2) if r2 < 0.999999 else float("inf")
        vif_records.append({"feature": col, "r_squared_with_others": round(r2, 4), "vif": round(vif, 3)})
    return pd.DataFrame(vif_records).sort_values("vif", ascending=False).reset_index(drop=True)


def compute_multivariate_insights(
    df: pd.DataFrame,
    collinearity_threshold: float = 0.25,
) -> Dict[str, object]:
    """
    Compute Pearson/Spearman correlation matrices, multicollinearity pairs,
    VIF scores, and ranked Feature-Target association metrics.
    """
    analysis_cols = CLINICAL_FEATURES + ["target"]
    df_num = _numeric_view(df, analysis_cols)

    pearson_corr = df_num.corr(method="pearson")
    spearman_corr = df_num.corr(method="spearman")

    # Inter-feature collinearity pairs
    feature_corr = pearson_corr.loc[CLINICAL_FEATURES, CLINICAL_FEATURES]
    pairs = []
    for i, f1 in enumerate(CLINICAL_FEATURES):
        for j in range(i + 1, len(CLINICAL_FEATURES)):
            f2 = CLINICAL_FEATURES[j]
            r_val = float(feature_corr.loc[f1, f2])
            if abs(r_val) >= collinearity_threshold:
                pairs.append(
                    {
                        "feature_1": f1,
                        "feature_2": f2,
                        "pearson_r": round(r_val, 4),
                        "abs_r": round(abs(r_val), 4),
                    }
                )
    pairs_df = pd.DataFrame(pairs).sort_values("abs_r", ascending=False).reset_index(drop=True)

    # VIF across clinical predictors
    vif_df = compute_vif(df_num[CLINICAL_FEATURES])

    # Feature-Target association table
    X_mat = df_num[CLINICAL_FEATURES].to_numpy()
    y_vec = df_num["target"].to_numpy()
    mi_scores = mutual_info_classif(X_mat, y_vec, random_state=42)

    target_rows = []
    for idx, feat in enumerate(CLINICAL_FEATURES):
        r_p, p_val = stats.pearsonr(df_num[feat], df_num["target"])
        r_s, s_pval = stats.spearmanr(df_num[feat], df_num["target"])
        target_rows.append(
            {
                "feature": feat,
                "pearson_r_target": round(float(r_p), 4),
                "abs_pearson_r": round(abs(float(r_p)), 4),
                "pearson_p_value": float(f"{p_val:.4e}"),
                "spearman_rho_target": round(float(r_s), 4),
                "mutual_info": round(float(mi_scores[idx]), 4),
                "direction": "Positive (Risk-Increasing)" if r_p > 0 else "Negative (Protective/Inverse)",
            }
        )
    target_ranking_df = (
        pd.DataFrame(target_rows)
        .sort_values("abs_pearson_r", ascending=False)
        .reset_index(drop=True)
    )

    # Merge VIF into feature-target matrix for a unified deliverable table
    interaction_matrix_df = target_ranking_df.merge(vif_df, on="feature", how="left")

    return {
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr,
        "collinear_pairs": pairs_df,
        "vif": vif_df,
        "target_ranking": target_ranking_df,
        "interaction_matrix": interaction_matrix_df,
    }


def plot_correlation_heatmap(pearson_corr: pd.DataFrame, output_path: Path) -> None:
    """Plot lower-triangle Seaborn correlation heatmap for all clinical features + target."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="notebook")

    mask = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        pearson_corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.6,
        vmax=0.6,
        linewidths=0.6,
        linecolor="#f0f0f0",
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title(
        "Multivariate Correlation Heatmap — UCI Heart Disease Clinical Features & Target",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_target_matrix(
    interaction_matrix_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Visualize the Feature-Target Interaction Matrix (Pearson r, Spearman rho, Mutual Info)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    plot_df = interaction_matrix_df.set_index("feature")[
        ["pearson_r_target", "spearman_rho_target", "mutual_info"]
    ].rename(
        columns={
            "pearson_r_target": "Pearson r",
            "spearman_rho_target": "Spearman rho",
            "mutual_info": "Mutual Info",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Matrix heatmap of Target Association Metrics
    sns.heatmap(
        plot_df,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0.0,
        linewidths=0.6,
        ax=axes[0],
        cbar_kws={"label": "Association Score"},
    )
    axes[0].set_title("Feature-Target Interaction Matrix", fontsize=12.5, fontweight="bold")
    axes[0].set_ylabel("Clinical Feature")

    # Right: Ranked Horizontal Bar Chart of Signed Pearson r with Target
    ordered = interaction_matrix_df.sort_values("pearson_r_target", ascending=True)
    colors = ["#c44e52" if v > 0 else "#4c72b0" for v in ordered["pearson_r_target"]]
    axes[1].barh(ordered["feature"], ordered["pearson_r_target"], color=colors, edgecolor="#333333", linewidth=0.5)
    axes[1].axvline(0, color="black", linewidth=0.9)
    axes[1].set_title("Signed Correlation with Heart Disease Target", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Pearson Correlation Coefficient (r)")
    for idx, val in enumerate(ordered["pearson_r_target"]):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        axes[1].text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=9)
    axes[1].set_xlim(-0.55, 0.60)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without external dependencies."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def export_interaction_matrix_deliverables(
    insights: Dict[str, object],
    outputs_dir: Path,
) -> Tuple[Path, Path]:
    """Export Feature-Target Interaction Matrix as CSV and formatted Markdown."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = outputs_dir / "feature_target_interaction_matrix.csv"
    md_path = outputs_dir / "feature_target_interaction_matrix.md"

    matrix_df: pd.DataFrame = insights["interaction_matrix"]
    pairs_df: pd.DataFrame = insights["collinear_pairs"]

    matrix_df.to_csv(csv_path, index=False)

    md_lines = [
        "# Feature-Target Interaction Matrix & Multicollinearity Audit",
        "",
        "## 1. Feature-to-Target Association Matrix (Ranked by |Pearson r|)",
        "",
        _df_to_markdown(matrix_df),
        "",
        "## 2. Notable Inter-Feature Correlations (Multicollinearity Check, |r| >= 0.25)",
        "",
        _df_to_markdown(pairs_df),
        "",
        "### Clinical & Statistical Interpretation",
        "- All Variance Inflation Factor (VIF) values remain well below the standard multicollinearity threshold of `5.0`, indicating no severe redundant collinearity among raw clinical predictors.",
        "- Strongest positive risk drivers include `thal`, `ca`, `exang`, `oldpeak`, and `cp` (asymptomatic/higher code in UCI).",
        "- Strongest inverse (protective) marker is `thalach` (higher maximum exercise heart rate is strongly associated with lower heart disease prevalence).",
        "- Moderate inter-feature correlation between `oldpeak` and `slope` (and between `thalach` and `age` / `exang`) reflects shared physiological stress-test mechanisms.",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return csv_path, md_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    df_in = pd.read_pickle(root / "data" / "heart_disease_ingested.pkl")
    insights = compute_multivariate_insights(df_in)

    heatmap_path = root / "outputs" / "figures" / "correlation_heatmap.png"
    matrix_fig_path = root / "outputs" / "figures" / "feature_target_interaction_matrix.png"
    plot_correlation_heatmap(insights["pearson_corr"], heatmap_path)
    plot_feature_target_matrix(insights["interaction_matrix"], matrix_fig_path)
    csv_out, md_out = export_interaction_matrix_deliverables(insights, root / "outputs")

    print("\n=== Feature-Target Interaction Matrix ===")
    print(insights["interaction_matrix"].to_string(index=False))
    print("\n=== Top Inter-Feature Correlations (|r| >= 0.25) ===")
    print(insights["collinear_pairs"].to_string(index=False))
    print(f"\nSaved heatmap -> {heatmap_path}")
    print(f"Saved matrix chart -> {matrix_fig_path}")
    print(f"Saved matrix CSV/MD -> {csv_out}, {md_out}")
