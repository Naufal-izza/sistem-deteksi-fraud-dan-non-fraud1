import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from generate_sample_data import generate_dataset
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text, plot_tree
from train_model import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_pipeline,
    evaluate_model,
)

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

    kaggle_csv = os.path.join(BASE_DIR, "Fraudulent_E-Commerce_Transaction_Data.csv")
    if os.path.exists(kaggle_csv):
        df = pd.read_csv(kaggle_csv)[FEATURES + [TARGET]].dropna().copy()
        dataset_name = "Fraudulent_E-Commerce_Transaction_Data.csv"
    else:
        df = generate_dataset(10000)
        dataset_name = "Sampel Otomatis (10.000 baris, rasio Fraud 5,01%)"

    if os.path.exists(model_bal_path) and os.path.exists(model_std_path) and os.path.exists(summary_path):
        m_std = joblib.load(model_std_path)
        m_bal = joblib.load(model_bal_path)
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        return m_std, m_bal, summary, df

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
    all_feature_names = NUMERIC_FEATURES + cat_names
    tree_rules = export_text(
        m_bal.named_steps["classifier"],
        feature_names=all_feature_names,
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

    return m_std, m_bal, summary, df


def get_feature_names(pipeline_model):
    ohe = pipeline_model.named_steps["preprocessor"].named_transformers_["cat"]
    return NUMERIC_FEATURES + list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))


def get_aggregated_importance(pipeline_model):
    names = get_feature_names(pipeline_model)
    imps = pipeline_model.named_steps["classifier"].feature_importances_
    agg = {f: 0.0 for f in FEATURES}
    for name, val in zip(names, imps):
        matched = False
        for cat in CATEGORICAL_FEATURES:
            if name.startswith(cat + "_"):
                agg[cat] += float(val)
                matched = True
                break
        if not matched and name in agg:
            agg[name] += float(val)
    return pd.DataFrame(
        {"Fitur": list(agg.keys()), "Kontribusi (%)": [v * 100 for v in agg.values()]}
    ).sort_values("Kontribusi (%)", ascending=True)


def plot_confusion_matrix_fig(cm_dict, title):
    mat = np.array([[cm_dict["TN"], cm_dict["FP"]], [cm_dict["FN"], cm_dict["TP"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Non-Fraud", "Pred: Fraud"], fontsize=9)
    ax.set_yticklabels(["Aktual: Non-Fraud", "Aktual: Fraud"], fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=10)

    labels = [["TN", "FP"], ["FN", "TP"]]
    thresh = mat.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if mat[i, j] > thresh else "#1e293b"
            ax.text(
                j, i, f"{labels[i][j]}\n{mat[i, j]:,}",
                ha="center", va="center", color=color, fontsize=10, fontweight="bold"
            )
    plt.tight_layout()
    return fig


def get_decision_path(pipeline_model, row_df):
    preprocessor = pipeline_model.named_steps["preprocessor"]
    clf = pipeline_model.named_steps["classifier"]
    feat_names = get_feature_names(pipeline_model)
    X_enc = preprocessor.transform(row_df)

    node_indicator = clf.decision_path(X_enc)
    node_index = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]
    tree = clf.tree_

    steps = []
    for node_id in node_index:
        if tree.children_left[node_id] == tree.children_right[node_id]:
            break
        feat_idx = tree.feature[node_id]
        threshold = tree.threshold[node_id]
        val = X_enc[0, feat_idx]
        op = "<=" if val <= threshold else ">"
        steps.append(f"**{feat_names[feat_idx]}** (nilai: `{val:.2f}`) {op} `{threshold:.2f}`")
    return steps


with st.spinner("Menyiapkan model Decision Tree & visualisasi..."):
    model_std, model_bal, summary, df_ref = load_or_train()

# Sidebar Ringkas
with st.sidebar:
    st.header("ℹ️ Informasi Penelitian")
    st.markdown(
        "**Judul:** Penerapan Model Algoritma Decision Tree untuk Klasifikasi Deteksi Transaksi Fraud & Non-Fraud pada Sistem E-Commerce"
    )
    st.metric("Total Data Aktif", f"{summary['total_rows']:,}")
    c_sb1, c_sb2 = st.columns(2)
    c_sb1.metric("Fraud", f"{summary['fraud_rows']:,}")
    c_sb2.metric("Non-Fraud", f"{summary['non_fraud_rows']:,}")
    st.caption(f"Sumber: {summary['dataset']}")
    st.divider()
    st.markdown("**8 Fitur Masukan:**\n- Transaction Amount\n- Payment Method\n- Product Category\n- Quantity\n- Customer Age\n- Device Used\n- Account Age Days\n- Transaction Hour")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Evaluasi & Diagram Imbalance",
    "🔍 Deteksi Transaksi Tunggal",
    "📁 Klasifikasi Batch (CSV)",
    "🌳 Pohon Keputusan & Dataset",
])

with tab1:
    st.subheader("Perbandingan Model: Standard vs Balanced (Class Weighting)")
    s = summary["standard"]
    b = summary["balanced"]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 1. Decision Tree Standard (Imbalanced)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{s['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{s['precision']*100:.2f}%")
        m3.metric("Recall", f"{s['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{s['f1_score']*100:.2f}%")
        st.pyplot(plot_confusion_matrix_fig(s["confusion_matrix"], "Confusion Matrix — Standard"))

    with col_b:
        st.markdown("#### 2. Decision Tree Balanced (`class_weight='balanced'`)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{b['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{b['precision']*100:.2f}%")
        m3.metric("Recall", f"{b['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{b['f1_score']*100:.2f}%")
        st.pyplot(plot_confusion_matrix_fig(b["confusion_matrix"], "Confusion Matrix — Balanced"))

    st.divider()
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Grafik Perbandingan Metrik Evaluasi")
        metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
        std_vals = [s["accuracy"]*100, s["precision"]*100, s["recall"]*100, s["f1_score"]*100]
        bal_vals = [b["accuracy"]*100, b["precision"]*100, b["recall"]*100, b["f1_score"]*100]

        fig_cmp, ax_cmp = plt.subplots(figsize=(5.5, 3.6))
        x = np.arange(len(metrics_names))
        w = 0.35
        ax_cmp.bar(x - w/2, std_vals, w, label="Standard (Imbalanced)", color="#94a3b8")
        ax_cmp.bar(x + w/2, bal_vals, w, label="Balanced (Class Weight)", color="#4f46e5")
        ax_cmp.set_xticks(x)
        ax_cmp.set_xticklabels(metrics_names)
        ax_cmp.set_ylim(0, 110)
        ax_cmp.set_ylabel("Persentase (%)")
        ax_cmp.legend(fontsize=8)
        ax_cmp.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_cmp)

    with ch2:
        st.markdown("#### Pengaruh Fitur (Feature Importance)")
        imp_df = get_aggregated_importance(model_bal)
        fig_imp, ax_imp = plt.subplots(figsize=(5.5, 3.6))
        ax_imp.barh(imp_df["Fitur"], imp_df["Kontribusi (%)"], color="#10b981")
        ax_imp.set_xlabel("Kontribusi (%)")
        ax_imp.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_imp)

with tab2:
    st.subheader("Simulasi Deteksi Transaksi E-Commerce")
    col_m, col_p1, col_p2 = st.columns([2, 1, 1])
    model_choice = col_m.radio(
        "Pilih Model Klasifikasi:",
        ["Decision Tree Balanced (Rekomendasi)", "Decision Tree Standard"],
        horizontal=True,
    )
    active_model = model_bal if "Balanced" in model_choice else model_std

    if "preset_vals" not in st.session_state:
        st.session_state.preset_vals = {
            "amount": 450.0, "pm": "credit card", "pc": "electronics", "qty": 3,
            "age": 25, "dev": "mobile", "acc": 12, "hour": 2
        }

    if col_p1.button("✅ Isi Contoh Normal", use_container_width=True):
        st.session_state.preset_vals = {
            "amount": 65.0, "pm": "debit card", "pc": "clothing", "qty": 1,
            "age": 34, "dev": "desktop", "acc": 240, "hour": 14
        }
    if col_p2.button("⚠️ Isi Contoh Fraud", use_container_width=True):
        st.session_state.preset_vals = {
            "amount": 750.0, "pm": "credit card", "pc": "electronics", "qty": 4,
            "age": 22, "dev": "mobile", "acc": 7, "hour": 2
        }

    pv = st.session_state.preset_vals
    pm_opts = ["credit card", "debit card", "bank transfer", "PayPal"]
    pc_opts = ["electronics", "clothing", "home & garden", "toys & games", "health & beauty"]
    dev_opts = ["mobile", "desktop", "tablet"]

    with st.form("single_tx_form"):
        c1, c2, c3, c4 = st.columns(4)
        tx_amount = c1.number_input("Transaction Amount ($)", min_value=1.0, max_value=10000.0, value=float(pv["amount"]), step=10.0)
        payment_method = c2.selectbox("Payment Method", pm_opts, index=pm_opts.index(pv["pm"]))
        product_category = c3.selectbox("Product Category", pc_opts, index=pc_opts.index(pv["pc"]))
        quantity = c4.number_input("Quantity", min_value=1, max_value=20, value=int(pv["qty"]))

        c5, c6, c7, c8 = st.columns(4)
        customer_age = c5.number_input("Customer Age", min_value=15, max_value=90, value=int(pv["age"]))
        device_used = c6.selectbox("Device Used", dev_opts, index=dev_opts.index(pv["dev"]))
        account_age = c7.number_input("Account Age Days", min_value=0, max_value=3650, value=int(pv["acc"]))
        tx_hour = c8.slider("Transaction Hour (0-23)", min_value=0, max_value=23, value=int(pv["hour"]))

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

        res_col1, res_col2 = st.columns([1.2, 1])
        with res_col1:
            if pred == 1:
                st.error(f"⚠️ **HASIL KLASIFIKASI: FRAUD (Terindikasi Kecurangan)** — Probabilitas Fraud: {proba[1]*100:.1f}%")
            else:
                st.success(f"✅ **HASIL KLASIFIKASI: NON-FRAUD (Transaksi Normal)** — Probabilitas Non-Fraud: {proba[0]*100:.1f}%")

            fig_prob, ax_prob = plt.subplots(figsize=(5, 1.8))
            ax_prob.barh(["Non-Fraud", "Fraud"], [proba[0]*100, proba[1]*100], color=["#10b981", "#e11d48"])
            ax_prob.set_xlim(0, 100)
            ax_prob.set_xlabel("Probabilitas (%)")
            ax_prob.grid(axis="x", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_prob)

        with res_col2:
            st.markdown("#### Jalur Keputusan (Decision Path)")
            steps = get_decision_path(active_model, row)
            for idx, step in enumerate(steps, 1):
                st.markdown(f"{idx}. {step}")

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
            n_non = len(df_out) - n_fraud

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Dianalisis", f"{len(df_out):,}")
            k2.metric("Terdeteksi FRAUD", f"{n_fraud:,}", f"{n_fraud/len(df_out)*100:.1f}%")
            k3.metric("NON-FRAUD", f"{n_non:,}", f"{n_non/len(df_out)*100:.1f}%")

            bc1, bc2 = st.columns(2)
            with bc1:
                fig_pie, ax_pie = plt.subplots(figsize=(4.5, 3.2))
                ax_pie.pie(
                    [n_non, n_fraud],
                    labels=["Non-Fraud", "Fraud"],
                    autopct="%1.1f%%",
                    colors=["#10b981", "#e11d48"],
                    startangle=90,
                )
                ax_pie.set_title("Proporsi Hasil Klasifikasi", fontsize=10, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig_pie)

            with bc2:
                fraud_by_pm = df_out.groupby(["Payment Method", "Prediksi"]).size().unstack(fill_value=0)
                fig_pm, ax_pm = plt.subplots(figsize=(4.8, 3.2))
                fraud_by_pm.plot(kind="bar", ax=ax_pm, color=["#e11d48", "#10b981"] if "FRAUD" in fraud_by_pm.columns else None)
                ax_pm.set_title("Hasil per Metode Pembayaran", fontsize=10, fontweight="bold")
                ax_pm.set_ylabel("Jumlah Transaksi")
                plt.xticks(rotation=15, fontsize=8)
                plt.tight_layout()
                st.pyplot(fig_pm)

            filter_opt = st.selectbox("Filter Tabel Hasil:", ["Semua", "Hanya FRAUD", "Hanya NON-FRAUD"])
            df_show = df_out
            if filter_opt == "Hanya FRAUD":
                df_show = df_out[df_out["Prediksi"] == "FRAUD"]
            elif filter_opt == "Hanya NON-FRAUD":
                df_show = df_out[df_out["Prediksi"] == "NON-FRAUD"]

            st.dataframe(df_show.head(200), use_container_width=True)
            st.download_button(
                "⬇️ Unduh Hasil Klasifikasi (CSV)",
                df_out.to_csv(index=False).encode("utf-8"),
                file_name="hasil_deteksi_fraud.csv",
                mime="text/csv",
            )
    else:
        st.info("Unggah file CSV (`sample_ecommerce_transactions.csv` atau `data_uji_fraud_non_fraud.csv`) untuk melihat grafik dan tabel klasifikasi massal.")

with tab4:
    st.subheader("Visualisasi Struktur Pohon Keputusan & Karakteristik Dataset")

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("#### Distribusi Kelas Dataset (Class Imbalance)")
        fig_dist, ax_dist = plt.subplots(figsize=(4.8, 3.2))
        ax_dist.pie(
            [summary["non_fraud_rows"], summary["fraud_rows"]],
            labels=["Non-Fraud (0)", "Fraud (1)"],
            autopct="%1.2f%%",
            colors=["#3b82f6", "#e11d48"],
            startangle=90,
        )
        plt.tight_layout()
        st.pyplot(fig_dist)

    with d2:
        st.markdown("#### Pola Jam Transaksi (Fraud vs Non-Fraud)")
        fig_hr, ax_hr = plt.subplots(figsize=(5.2, 3.2))
        df_sample = df_ref.sample(min(5000, len(df_ref)), random_state=42)
        ax_hr.hist(df_sample[df_sample[TARGET] == 0]["Transaction Hour"], bins=24, alpha=0.55, label="Non-Fraud", color="#3b82f6", density=True)
        ax_hr.hist(df_sample[df_sample[TARGET] == 1]["Transaction Hour"], bins=24, alpha=0.65, label="Fraud", color="#e11d48", density=True)
        ax_hr.set_xlabel("Jam Transaksi (0–23)")
        ax_hr.set_ylabel("Kepadatan")
        ax_hr.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_hr)

    st.divider()
    st.markdown("#### Diagram Pohon Keputusan (Decision Tree Balanced — Maks. 3 Level)")
    depth_view = st.slider("Kedalaman Pohon yang Ditampilkan:", min_value=2, max_value=4, value=3)
    fig_tree, ax_tree = plt.subplots(figsize=(16, 7))
    plot_tree(
        model_bal.named_steps["classifier"],
        feature_names=get_feature_names(model_bal),
        class_names=["Non-Fraud", "Fraud"],
        filled=True,
        rounded=True,
        max_depth=depth_view,
        fontsize=8,
        ax=ax_tree,
    )
    plt.tight_layout()
    st.pyplot(fig_tree)

    with st.expander("Lihat Aturan Teks Lengkap (Decision Rules)"):
        st.code(summary.get("tree_rules_preview", ""), language="text")
