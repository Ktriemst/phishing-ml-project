"""End-to-end Phishing Website Detection ML Pipeline (ITCS 3156 Course Project)."""

from __future__ import annotations

import gzip
import json
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
DATA_CSV = PROJECT_DIR / "data" / "phishing_websites.csv"
FIG_DIR = PROJECT_DIR / "figures"
RESULTS_JSON = PROJECT_DIR / "results_summary.json"

OPENML_CACHE = Path.home() / "scikit_learn_data" / "openml" / "openml.org" / "data" / "v1" / "download" / "1798106" / "PhishingWebsites.arff.gz"
OPENML_URL = "https://www.openml.org/data/v1/download/1798106/PhishingWebsites.arff.gz"


def load_dataset() -> pd.DataFrame:
    if DATA_CSV.exists():
        return pd.read_csv(DATA_CSV)

    arff_gz = OPENML_CACHE
    if not arff_gz.exists():
        arff_gz.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(OPENML_URL, arff_gz)

    with gzip.open(arff_gz, "rt", encoding="utf-8") as f:
        data, _ = arff.loadarff(f)
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.decode("utf-8").astype(int)
    # In UCI Phishing Websites, Result == -1 indicates Phishing, 1 indicates Legitimate
    df["is_phishing"] = (df["Result"] == -1).astype(int)
    df = df.drop(columns=["Result"])
    DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_CSV, index=False)
    return df


def run_eda(df: pd.DataFrame) -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Class distribution
    counts = df["is_phishing"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Legitimate (0)", "Phishing (1)"], [counts[0], counts[1]], color=["#2563EB", "#DC2626"])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 120, f"{int(b.get_height()):,}", ha="center", fontweight="bold")
    ax.set_title("Class Distribution (N = 11,055 Websites)")
    ax.set_ylabel("Sample Count")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_class_distribution.png", dpi=180)
    plt.close()

    # 2. Top correlated features with is_phishing
    corrs = df.corr(numeric_only=True)["is_phishing"].drop("is_phishing").sort_values(key=abs, ascending=False)
    top12 = corrs.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#DC2626" if v > 0 else "#2563EB" for v in top12.values]
    ax.barh(top12.index, top12.values, color=colors)
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_title("Top 12 Features Correlated with Phishing Label")
    ax.set_xlabel("Pearson Correlation with is_phishing")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_feature_correlations.png", dpi=180)
    plt.close()

    return {
        "n_samples": int(df.shape[0]),
        "n_features": int(df.shape[1] - 1),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "legitimate_count": int(counts[0]),
        "phishing_count": int(counts[1]),
        "top_correlations": {k: round(float(v), 4) for k, v in corrs.head(8).items()},
    }


def main() -> None:
    df = load_dataset()
    eda_stats = run_eda(df)

    X = df.drop(columns=["is_phishing"]).values
    y = df["is_phishing"].values
    feature_names = list(df.drop(columns=["is_phishing"]).columns)

    # Stratified 70 / 15 / 15 split
    X_trn, X_tmp, y_trn, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_vld, X_tst, y_vld, y_tst = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)

    scaler = StandardScaler()
    X_trn_sc = scaler.fit_transform(X_trn)
    X_vld_sc = scaler.transform(X_vld)
    X_tst_sc = scaler.transform(X_tst)

    # Tune k for k-NN on validation set
    best_k, best_knn_f1 = 1, -1.0
    for k in (3, 5, 7, 9, 11):
        m = KNeighborsClassifier(n_neighbors=k)
        m.fit(X_trn_sc, y_trn)
        f1 = f1_score(y_vld, m.predict(X_vld_sc))
        if f1 > best_knn_f1:
            best_knn_f1, best_k = f1, k

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        f"k-NN (k={best_k})": (KNeighborsClassifier(n_neighbors=best_k), True),
        "MLP Neural Network": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42), True),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1), False),
    }

    metrics_list = []
    roc_data = {}
    cms = {}

    for name, (clf, needs_scale) in models.items():
        Xtr = X_trn_sc if needs_scale else X_trn
        Xte = X_tst_sc if needs_scale else X_tst

        t0 = time.perf_counter()
        clf.fit(Xtr, y_trn)
        fit_sec = time.perf_counter() - t0

        y_pred = clf.predict(Xte)
        y_prob = clf.predict_proba(Xte)[:, 1]

        metrics_list.append({
            "model": name,
            "accuracy": round(float(accuracy_score(y_tst, y_pred)), 4),
            "precision": round(float(precision_score(y_tst, y_pred)), 4),
            "recall": round(float(recall_score(y_tst, y_pred)), 4),
            "f1": round(float(f1_score(y_tst, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_tst, y_prob)), 4),
            "fit_seconds": round(float(fit_sec), 3),
        })
        fpr, tpr, _ = roc_curve(y_tst, y_prob)
        roc_data[name] = (fpr, tpr, metrics_list[-1]["roc_auc"])
        cms[name] = confusion_matrix(y_tst, y_pred)

        if name == "Random Forest":
            importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
            top_rf = {k: round(float(v), 4) for k, v in importances.head(8).items()}

    # 3. Model comparison bar chart
    mdf = pd.DataFrame(metrics_list)
    ax = mdf.set_index("model")[["accuracy", "precision", "recall", "f1", "roc_auc"]].plot(
        kind="bar", figsize=(10, 5), ylim=(0.88, 1.01)
    )
    ax.set_title("Test Set Performance Comparison Across 4 Models")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.xticks(rotation=15, ha="right")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_model_comparison.png", dpi=180)
    plt.close()

    # 4. ROC curves + Best Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#64748B")
    axes[0].set_title("ROC Curves (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    best_model = max(metrics_list, key=lambda x: x["f1"])["model"]
    disp = ConfusionMatrixDisplay(confusion_matrix=cms[best_model], display_labels=["Legit", "Phishing"])
    disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title(f"Confusion Matrix: {best_model}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_roc_and_confusion.png", dpi=180)
    plt.close()

    summary = {
        "eda": eda_stats,
        "splits": {"train": int(len(X_trn)), "val": int(len(X_vld)), "test": int(len(X_tst))},
        "best_knn_k": best_k,
        "test_metrics": metrics_list,
        "top_rf_importances": top_rf,
    }
    RESULTS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
