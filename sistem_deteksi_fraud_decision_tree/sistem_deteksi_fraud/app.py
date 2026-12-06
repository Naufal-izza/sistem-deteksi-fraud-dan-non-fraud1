"""
app.py
Aplikasi Web Streamlit: Sistem Deteksi Transaksi Fraud E-Commerce (Decision Tree)
Kelompok 5 - Teknik Informatika Universitas Pamulang (2026)

Cara menjalankan:
  streamlit run app.py
"""

import json
import os
import joblib
import pandas as pd
import streamlit as st
from train_model import FEATURES, TARGET, build_pipeline, evaluate_model

st.set_page_config(
    page_title="Sistem Deteksi Fraud E-Commerce - Decision Tree",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Sistem Klasifikasi Deteksi Transaksi Fraud E-Commerce")
st.caption("Implementasi Algoritma Decision Tree | Kelompok 5 — Teknik Informatika Universitas Pamulang")


@st.cache_resource
def load_or_train():
    if os.path.exists("artifacts/model_dt_balanced.joblib") and os.path.exists("artifacts/metrics_summary.json"):
        m_std = joblib.load("artifacts/model_dt_standard.joblib")
        m_bal = joblib.load("artifacts/model_dt_balanced.joblib")
        with open("artifacts/metrics_summary.json", encoding="utf-8") as f:
            summary = json.load(f)
        return m_std, m_bal, summary
    return None, None, None


model_std, model_bal, summary = load_or_train()

if model_bal is None:
    st.warning(
        "Model belum dilatih. Jalankan `python generate_sample_data.py` lalu `python train_model.py` di terminal, "
        "atau letakkan file `Fraudulent_E-Commerce_Transaction_Data.csv` dari Kaggle di folder ini lalu jalankan `python train_model.py`."
    )
    st.stop()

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
