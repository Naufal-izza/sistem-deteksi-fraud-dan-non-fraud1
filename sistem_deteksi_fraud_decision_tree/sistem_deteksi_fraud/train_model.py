"""
train_model.py
Training & Evaluasi Model Decision Tree untuk Deteksi Transaksi Fraud E-Commerce
Sesuai Laporan Kelompok 5 - Teknik Informatika Universitas Pamulang (2026)

Fitur masukan (8 fitur):
1. Transaction Amount
2. Payment Method
3. Product Category
4. Quantity
5. Customer Age
6. Device Used
7. Account Age Days
8. Transaction Hour

Target: Is Fraudulent (0 = Non-Fraud, 1 = Fraud)
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURES = [
    "Transaction Amount",
    "Payment Method",
    "Product Category",
    "Quantity",
    "Customer Age",
    "Device Used",
    "Account Age Days",
    "Transaction Hour",
]
NUMERIC_FEATURES = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
]
CATEGORICAL_FEATURES = [
    "Payment Method",
    "Product Category",
    "Device Used",
]
TARGET = "Is Fraudulent"


def load_dataset(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"File dataset '{csv_path}' tidak ditemukan. "
            "Unduh dari Kaggle (Fraudulent E-Commerce Transaction Data) "
            "atau jalankan 'python generate_sample_data.py' terlebih dahulu."
        )
    df = pd.read_csv(csv_path)
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom berikut tidak ditemukan di dataset: {missing_cols}")
    df = df[FEATURES + [TARGET]].dropna().copy()
    return df


def build_pipeline(max_depth: int = 6, min_samples_split: int = 20, class_weight=None) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        class_weight=class_weight,
        random_state=42,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
        },
        "report": classification_report(y_test, y_pred, target_names=["Non-Fraud", "Fraud"], zero_division=0),
    }


def main():
    default_kaggle = "Fraudulent_E-Commerce_Transaction_Data.csv"
    sample_csv = "sample_ecommerce_transactions.csv"
    csv_path = default_kaggle if os.path.exists(default_kaggle) else sample_csv

    print(f"[1/4] Memuat dataset: {csv_path}")
    df = load_dataset(csv_path)
    total = len(df)
    fraud_count = int((df[TARGET] == 1).sum())
    non_fraud_count = int((df[TARGET] == 0).sum())
    print(f"      Total baris: {total:,} | Fraud: {fraud_count:,} ({fraud_count/total*100:.2f}%) | Non-Fraud: {non_fraud_count:,} ({non_fraud_count/total*100:.2f}%)")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[2/4] Melatih Model 1: Decision Tree Standard (Tanpa Penanganan Class Imbalance)...")
    model_standard = build_pipeline(max_depth=6, min_samples_split=20, class_weight=None)
    model_standard.fit(X_train, y_train)
    metrics_standard = evaluate_model(model_standard, X_test, y_test)

    print("[3/4] Melatih Model 2: Decision Tree Balanced (class_weight='balanced')...")
    model_balanced = build_pipeline(max_depth=6, min_samples_split=20, class_weight="balanced")
    model_balanced.fit(X_train, y_train)
    metrics_balanced = evaluate_model(model_balanced, X_test, y_test)

    print("\n=== HASIL EVALUASI MODEL STANDARD (IMBALANCED) ===")
    print(f"Accuracy : {metrics_standard['accuracy']*100:.2f}%")
    print(f"Precision: {metrics_standard['precision']*100:.2f}%")
    print(f"Recall   : {metrics_standard['recall']*100:.2f}%")
    print(f"F1-Score : {metrics_standard['f1_score']*100:.2f}%")
    print(f"Confusion Matrix: {metrics_standard['confusion_matrix']}")

    print("\n=== HASIL EVALUASI MODEL BALANCED (CLASS WEIGHTED) ===")
    print(f"Accuracy : {metrics_balanced['accuracy']*100:.2f}%")
    print(f"Precision: {metrics_balanced['precision']*100:.2f}%")
    print(f"Recall   : {metrics_balanced['recall']*100:.2f}%")
    print(f"F1-Score : {metrics_balanced['f1_score']*100:.2f}%")
    print(f"Confusion Matrix: {metrics_balanced['confusion_matrix']}")

    ohe = model_balanced.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + cat_names
    tree_rules = export_text(
        model_balanced.named_steps["classifier"],
        feature_names=feature_names,
        max_depth=4,
    )

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model_standard, "artifacts/model_dt_standard.joblib")
    joblib.dump(model_balanced, "artifacts/model_dt_balanced.joblib")

    summary = {
        "dataset": csv_path,
        "total_rows": total,
        "fraud_rows": fraud_count,
        "non_fraud_rows": non_fraud_count,
        "standard": {k: v for k, v in metrics_standard.items() if k != "report"},
        "balanced": {k: v for k, v in metrics_balanced.items() if k != "report"},
        "tree_rules_preview": tree_rules,
    }
    with open("artifacts/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[4/4] Model dan hasil evaluasi berhasil disimpan ke folder 'artifacts/'.")


if __name__ == "__main__":
    main()
