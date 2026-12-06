import json
import os
import joblib
import pandas as pd
import streamlit as st
from generate_sample_data import generate_dataset
from train_model import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_pipeline,
    evaluate_model,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text

st.set_page_config(
    page_title="Sistem Deteksi Fraud E-Commerce - Decision Tree",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Sistem Klasifikasi Deteksi Transaksi Fraud E-Commerce")
st.caption("Implementasi Algoritma Decision Tree | Kelompok 5 — Teknik Informatika Universitas Pamulang")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")


@st.cache_resource
def load_or_train():
    model_std_path = os.path.join(ARTIFACTS_DIR, "model_dt_standard.joblib")
    model_bal_path = os.path.join(ARTIFACTS_DIR, "model_dt_balanced.joblib")
    summary_path = os.path.join(ARTIFACTS_DIR, "metrics_summary.json")

    if os.path.exists(model_bal_path) and os.path.exists(model_std_path) and os.path.exists(summary_path):
        m_std = joblib.load(model_std_path)
        m_bal = joblib.load(model_bal_path)
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        return m_std, m_bal, summary

    kaggle_csv = os.path.join(BASE_DIR, "Fraudulent_E-Commerce_Transaction_Data.csv")
    if os.path.exists(kaggle_csv):
        df = pd.read_csv(kaggle_csv)[FEATURES + [TARGET]].dropna().copy()
        dataset_name = "Fraudulent_E-Commerce_Transaction_Data.csv"
    else:
        df = generate_dataset(10000)
        dataset_name = "Sampel Otomatis (10.000 baris, rasio Fraud 5,01%)"

    X = df[FEATURES]
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    m_std = build_pipeline(max_depth=6, min_samples_split=20, class_weight=None)
    m_std.fit(X_train, y_train)
    metrics_std = evaluate_model(m_std, X_test, y_test)

    m_bal = build_pipeline(max_depth=6, min_samples_split=20, class_weight="balanced")
    m_bal.fit(X_train, y_train)
    metrics_bal = evaluate_model(m_bal, X_test, y_test)

    ohe = m_bal.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    tree_rules = export_text(
        m_bal.named_steps["classifier"],
        feature_names=NUMERIC_FEATURES + cat_names,
        max_depth=4,
    )

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(m_std, model_std_path)
    joblib.dump(m_bal, model_bal_path)

    summary = {
        "dataset": dataset_name,
        "total_rows": int(len(df)),
        "fraud_rows": int((y == 1).sum()),
        "non_fraud_rows": int((y == 0).sum()),
        "standard": {k: v for k, v in metrics_std.items() if k != "report"},
        "balanced": {k: v for k, v in metrics_bal.items() if k != "report"},
        "tree_rules_preview": tree_rules,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return m_std, m_bal, summary


with st.spinner("Menyiapkan model Decision Tree..."):
    model_std, model_bal, summary = load_or_train()

tab1, tab2, tab3 = st.tabs([
    "📊 Evaluasi & Perbandingan Imbalance",
    "🔍 Deteksi Transaksi Tunggal",
    "📁 Klasifikasi Batch (CSV)",
])

with tab1:
    st.subheader("Perbandingan Model: Standard vs Balanced (Class Weighting)")
    st.info(
        f"Dataset aktif: **{summary['dataset']}** | Total: **{summary['total_rows']:,}** transaksi "
        f"(Fraud: **{summary['fraud_rows']:,}**, Non-Fraud: **{summary['non_fraud_rows']:,}**)"
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 1. Decision Tree Standard (Tanpa Penanganan Imbalance)")
        s = summary["standard"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{s['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{s['precision']*100:.2f}%")
        m3.metric("Recall", f"{s['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{s['f1_score']*100:.2f}%")
        st.json(s["confusion_matrix"])

    with col_b:
        st.markdown("#### 2. Decision Tree Balanced (`class_weight='balanced'`)")
        b = summary["balanced"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{b['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{b['precision']*100:.2f}%")
        m3.metric("Recall", f"{b['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{b['f1_score']*100:.2f}%")
        st.json(b["confusion_matrix"])

    with st.expander("Lihat Aturan Pohon Keputusan (Decision Tree Rules)"):
        st.code(summary.get("tree_rules_preview", ""), language="text")

with tab2:
    st.subheader("Simulasi Deteksi Transaksi E-Commerce")
    model_choice = st.radio(
        "Pilih Model Klasifikasi:",
        ["Decision Tree Balanced (Rekomendasi)", "Decision Tree Standard"],
        horizontal=True,
    )
    active_model = model_bal if "Balanced" in model_choice else model_std

    with st.form("single_tx_form"):
        c1, c2, c3, c4 = st.columns(4)
        tx_amount = c1.number_input("Transaction Amount ($)", min_value=1.0, max_value=10000.0, value=450.0, step=10.0)
        payment_method = c2.selectbox("Payment Method", ["credit card", "debit card", "bank transfer", "PayPal"])
        product_category = c3.selectbox("Product Category", ["electronics", "clothing", "home & garden", "toys & games", "health & beauty"])
        quantity = c4.number_input("Quantity", min_value=1, max_value=20, value=3)

        c5, c6, c7, c8 = st.columns(4)
        customer_age = c5.number_input("Customer Age", min_value=15, max_value=90, value=25)
        device_used = c6.selectbox("Device Used", ["mobile", "desktop", "tablet"])
        account_age = c7.number_input("Account Age Days", min_value=0, max_value=3650, value=12)
        tx_hour = c8.slider("Transaction Hour (0-23)", min_value=0, max_value=23, value=2)

        submitted = st.form_submit_button("🔎 Klasifikasikan Transaksi", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "Transaction Amount": tx_amount,
            "Payment Method": payment_method,
            "Product Category": product_category,
            "Quantity": quantity,
            "Customer Age": customer_age,
            "Device Used": device_used,
            "Account Age Days": account_age,
            "Transaction Hour": tx_hour,
        }])
        pred = int(active_model.predict(row)[0])
        proba = active_model.predict_proba(row)[0]

        if pred == 1:
            st.error(f"⚠️ **HASIL KLASIFIKASI: FRAUD (Terindikasi Kecurangan)** — Probabilitas Fraud: {proba[1]*100:.1f}%")
        else:
            st.success(f"✅ **HASIL KLASIFIKASI: NON-FRAUD (Transaksi Normal)** — Probabilitas Non-Fraud: {proba[0]*100:.1f}%")

with tab3:
    st.subheader("Klasifikasi Massal dari File CSV")
    uploaded = st.file_uploader("Unggah file CSV transaksi e-commerce", type=["csv"])
    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in df_up.columns]
        if missing:
            st.error(f"Kolom wajib berikut tidak ditemukan di CSV: {missing}")
        else:
            preds = model_bal.predict(df_up[FEATURES])
            probs = model_bal.predict_proba(df_up[FEATURES])[:, 1]
            df_out = df_up.copy()
            df_out["Prediksi"] = ["FRAUD" if p == 1 else "NON-FRAUD" for p in preds]
            df_out["Probabilitas_Fraud"] = (probs * 100).round(2)

            n_fraud = int((preds == 1).sum())
            st.write(f"Total dianalisis: **{len(df_out):,}** | Terdeteksi Fraud: **{n_fraud:,}** | Non-Fraud: **{len(df_out)-n_fraud:,}**")
            st.dataframe(df_out.head(100), use_container_width=True)
            st.download_button(
                "⬇️ Unduh Hasil Klasifikasi (CSV)",
                df_out.to_csv(index=False).encode("utf-8"),
                file_name="hasil_deteksi_fraud.csv",
                mime="text/csv",
            )
