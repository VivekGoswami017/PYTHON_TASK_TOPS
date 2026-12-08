"""
Section C: Cardiac Risk Stratification & Clinical Decision Support System
-----------------------------------------------------------------------
Implements and benchmarks data-driven predictive models (Logistic Regression,
Random Forest, Gradient Boosting) against static rule-based hospital thresholds
(e.g., chol > 240 mg/dL), performs 5-fold stratified cross-validation and held-out
test evaluation, generates ROC & performance comparisons, and constructs a
three-tier Cardiac Risk Stratification framework (Low / Moderate / High Risk).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_ingestion import CATEGORICAL_COLUMNS


NUMERICAL_MODEL_COLS: List[str] = [
    "age",
    "trestbps",
    "chol_iqr_capped",
    "thalach_iqr_capped",
    "oldpeak",
    "age_adjusted_max_hr",
    "hr_deficit",
    "chol_age_ratio",
    "bp_chol_index",
]


def _compute_classification_metrics(
    name: str,
    category: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> Dict[str, object]:
    """Compute clinical classification and confusion-matrix metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "system": name,
        "approach_type": category,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_static_rules(df_test: pd.DataFrame) -> Tuple[List[Dict[str, object]], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Evaluate static clinical threshold rules on the held-out test cohort."""
    y_true = df_test["target"].to_numpy()
    results = []
    rule_preds = {}

    # Rule 1: Hospital rule from Section A Q5 (chol > 240)
    pred_chol = (df_test["chol"].astype(float) > 240).astype(int).to_numpy()
    results.append(
        _compute_classification_metrics(
            "Rule 1: Chol > 240 mg/dL",
            "Static Rule-Based",
            y_true,
            pred_chol,
            pred_chol,
        )
    )
    rule_preds["Rule 1: Chol > 240 mg/dL"] = (pred_chol, pred_chol)

    # Rule 2: Dual metabolic-BP threshold (chol > 240 OR trestbps > 140)
    pred_dual = (
        (df_test["chol"].astype(float) > 240) | (df_test["trestbps"].astype(float) > 140)
    ).astype(int).to_numpy()
    results.append(
        _compute_classification_metrics(
            "Rule 2: Chol > 240 OR BP > 140",
            "Static Rule-Based",
            y_true,
            pred_dual,
            pred_dual,
        )
    )
    rule_preds["Rule 2: Chol > 240 OR BP > 140"] = (pred_dual, pred_dual)

    # Rule 3: Multi-factor heuristic risk count >= 2
    risk_points = (
        (df_test["age"].astype(float) >= 55).astype(int)
        + (df_test["chol"].astype(float) > 240).astype(int)
        + (df_test["trestbps"].astype(float) >= 140).astype(int)
        + (df_test["fbs"].astype(int) == 1).astype(int)
        + (df_test["exang"].astype(int) == 1).astype(int)
    )
    pred_heuristic = (risk_points >= 2).astype(int).to_numpy()
    results.append(
        _compute_classification_metrics(
            "Rule 3: Multi-Factor Heuristic (>=2 flags)",
            "Static Rule-Based",
            y_true,
            pred_heuristic,
            risk_points.to_numpy() / 5.0,
        )
    )
    rule_preds["Rule 3: Multi-Factor Heuristic (>=2 flags)"] = (pred_heuristic, risk_points.to_numpy() / 5.0)

    return results, rule_preds


def build_ml_pipelines() -> Dict[str, Pipeline]:
    """Create leak-free scikit-learn preprocessing + classifier pipelines."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_MODEL_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=2000, C=0.5, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42)),
            ]
        ),
    }
    return models


def run_clinical_decision_support(
    df_cleaned: pd.DataFrame,
    outputs_dir: Path,
) -> Dict[str, object]:
    """
    Execute train/test evaluation, 5-fold cross-validation, rule-based
    benchmarking, risk stratification, and figure generation.
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = outputs_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = NUMERICAL_MODEL_COLS + CATEGORICAL_COLUMNS
    X = df_cleaned[feature_cols].copy()
    for col in CATEGORICAL_COLUMNS:
        X[col] = X[col].astype("int64").astype(str)
    y = df_cleaned["target"].astype("int64").to_numpy()

    # Preserve raw columns needed by static rules during train/test split
    train_idx, test_idx = train_test_split(
        df_cleaned.index,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y[df_cleaned.index.get_indexer(train_idx)], y[df_cleaned.index.get_indexer(test_idx)]
    df_test_raw = df_cleaned.loc[test_idx].copy()

    # 1. Static rule-based baselines
    rule_results, rule_preds = evaluate_static_rules(df_test_raw)

    # 2. Predictive ML pipelines
    pipelines = build_ml_pipelines()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ml_results = []
    cv_summary = {}
    roc_data = {}
    fitted_models = {}

    for model_name, pipe in pipelines.items():
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
        )
        cv_summary[model_name] = {
            "cv_accuracy_mean": round(float(cv_scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(cv_scores["test_accuracy"].std()), 4),
            "cv_recall_mean": round(float(cv_scores["test_recall"].mean()), 4),
            "cv_roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores["test_roc_auc"].std()), 4),
        }

        pipe.fit(X_train, y_train)
        fitted_models[model_name] = pipe
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        ml_results.append(
            _compute_classification_metrics(
                model_name,
                "Data-Driven Predictive Model",
                y_test,
                y_pred,
                y_prob,
            )
        )
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[model_name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

    metrics_df = pd.DataFrame(rule_results + ml_results)
    metrics_csv = outputs_dir / "model_vs_rule_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    # 3. Select best model by ROC-AUC on held-out test set for Risk Stratification
    best_ml_row = max(ml_results, key=lambda r: (r["roc_auc"], r["recall_sensitivity"]))
    best_model_name = str(best_ml_row["system"])
    best_pipe = fitted_models[best_model_name]
    test_probs = best_pipe.predict_proba(X_test)[:, 1]

    strat_df = df_test_raw[["age", "sex", "cp", "trestbps", "chol", "thalach", "oldpeak", "target"]].copy()
    strat_df["predicted_risk_prob"] = np.round(test_probs, 4)
    strat_df["risk_tier"] = pd.cut(
        strat_df["predicted_risk_prob"],
        bins=[-0.01, 0.30, 0.70, 1.01],
        labels=["Low Risk (<0.30)", "Moderate Risk (0.30-0.70)", "High Risk (>=0.70)"],
    )
    strat_summary = (
        strat_df.groupby("risk_tier", observed=False)
        .agg(
            patient_count=("target", "count"),
            actual_disease_cases=("target", "sum"),
            observed_disease_rate=("target", "mean"),
            mean_predicted_prob=("predicted_risk_prob", "mean"),
        )
        .reset_index()
    )
    strat_summary["cohort_share_pct"] = (100.0 * strat_summary["patient_count"] / len(strat_df)).round(2)
    strat_summary["observed_disease_rate_pct"] = (100.0 * strat_summary["observed_disease_rate"]).round(2)
    strat_summary["mean_predicted_prob"] = strat_summary["mean_predicted_prob"].round(4)

    tiers_csv = outputs_dir / "risk_stratification_tiers.csv"
    strat_summary.to_csv(tiers_csv, index=False)
    strat_df.to_csv(outputs_dir / "test_cohort_risk_scores.csv", index=False)

    # 4. Extract top feature importances from Random Forest for clinical interpretability
    rf_pipe = fitted_models["Random Forest"]
    prep = rf_pipe.named_steps["prep"]
    feature_names_out = prep.get_feature_names_out()
    rf_importances = rf_pipe.named_steps["clf"].feature_importances_
    imp_df = (
        pd.DataFrame({"feature": feature_names_out, "importance": rf_importances})
        .sort_values("importance", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )
    imp_df["importance"] = imp_df["importance"].round(4)

    # 5. Generate Visualizations
    _plot_model_vs_rule_comparison(metrics_df, figures_dir / "model_vs_rule_comparison.png")
    _plot_roc_comparison(y_test, roc_data, rule_preds, figures_dir / "roc_curves_comparison.png")
    _plot_risk_stratification(strat_summary, imp_df, best_model_name, figures_dir / "risk_stratification_summary.png")

    summary_payload = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_positive_cases": int(y_test.sum()),
        "test_negative_cases": int((1 - y_test).sum()),
        "best_model_name": best_model_name,
        "cv_summary": cv_summary,
        "metrics_table": metrics_df.to_dict(orient="records"),
        "risk_stratification": strat_summary.to_dict(orient="records"),
        "top_rf_features": imp_df.to_dict(orient="records"),
    }
    summary_json = outputs_dir / "clinical_framework_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return summary_payload


def _plot_model_vs_rule_comparison(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Plot grouped bar comparison of Accuracy, Recall, Precision, F1, and ROC-AUC."""
    sns.set_theme(style="whitegrid", context="notebook")
    melted = metrics_df.melt(
        id_vars=["system", "approach_type"],
        value_vars=["accuracy", "recall_sensitivity", "precision", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "accuracy": "Accuracy",
        "recall_sensitivity": "Recall (Sensitivity)",
        "precision": "Precision",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    sns.barplot(data=melted, x="system", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_title(
        "Held-Out Test Performance: Static Rule-Based Thresholds vs. Predictive ML Models",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Score (0.0 to 1.0)")
    ax.set_ylim(0, 1.08)
    plt.xticks(rotation=20, ha="right")
    ax.legend(title="Evaluation Metric", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_comparison(
    y_test: np.ndarray,
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    rule_preds: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot ROC curves for ML models alongside operating points of static rules."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9, 7))

    colors = {"Logistic Regression": "#1f77b4", "Random Forest": "#2ca02c", "Gradient Boosting": "#d62728"}
    for name, (fpr, tpr, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2.3, color=colors.get(name), label=f"{name} (AUC = {auc_val:.3f})")

    markers = ["X", "D", "s"]
    rule_colors = ["#ff7f0e", "#9467bd", "#8c564b"]
    for idx, (rule_name, (y_pred, _)) in enumerate(rule_preds.items()):
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        fpr_pt = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tpr_pt = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ax.scatter(
            [fpr_pt],
            [tpr_pt],
            s=120,
            marker=markers[idx % len(markers)],
            color=rule_colors[idx % len(rule_colors)],
            edgecolor="black",
            zorder=5,
            label=f"{rule_name} (TPR={tpr_pt:.2f}, FPR={fpr_pt:.2f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Chance (AUC = 0.500)")
    ax.set_title("ROC Curve Comparison: Predictive Models vs. Static Rules", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_risk_stratification(
    strat_summary: pd.DataFrame,
    imp_df: pd.DataFrame,
    best_model_name: str,
    output_path: Path,
) -> None:
    """Plot risk tier calibration and top Random Forest clinical feature drivers."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    tier_colors = ["#4caf50", "#ff9800", "#e53935"]
    bars = axes[0].bar(
        strat_summary["risk_tier"].astype(str),
        strat_summary["observed_disease_rate_pct"],
        color=tier_colors,
        edgecolor="#333333",
        linewidth=0.7,
    )
    for bar, (_, row) in zip(bars, strat_summary.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"{row['observed_disease_rate_pct']:.1f}%\n(n={int(row['patient_count'])})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylim(0, 112)
    axes[0].set_title(f"Cardiac Risk Tier Calibration ({best_model_name})", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Observed Heart Disease Rate (%)")
    axes[0].tick_params(axis="x", rotation=10)

    clean_names = (
        imp_df["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    axes[1].barh(clean_names[::-1], imp_df["importance"][::-1], color="#2b5c8f", edgecolor="#333333", linewidth=0.5)
    axes[1].set_title("Top 12 Clinical Drivers (Random Forest Importance)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Relative Feature Importance")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    from src.feature_engineering import run_feature_engineering
    from src.outlier_detection import analyze_and_handle_outliers

    root = Path(__file__).resolve().parents[1]
    df_in = pd.read_pickle(root / "data" / "heart_disease_ingested.pkl")
    df_out, _ = analyze_and_handle_outliers(df_in)
    df_clean, _, _ = run_feature_engineering(df_out, root)
    summary = run_clinical_decision_support(df_clean, root / "outputs")

    print("\n=== Held-Out Test Comparison: Rules vs. ML Models ===")
    print(pd.DataFrame(summary["metrics_table"]).to_string(index=False))
    print("\n=== 5-Fold Stratified CV Summary (Training Cohort) ===")
    print(pd.DataFrame(summary["cv_summary"]).T.to_string())
    print("\n=== Cardiac Risk Stratification Tiers ===")
    print(pd.DataFrame(summary["risk_stratification"]).to_string(index=False))
