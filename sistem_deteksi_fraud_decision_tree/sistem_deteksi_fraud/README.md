# Sistem Klasifikasi Deteksi Transaksi Fraud E-Commerce (Decision Tree)

Proyek ini merupakan implementasi sistem untuk laporan tugas kelompok **Metode Penelitian — Teknik Informatika Universitas Pamulang (2026)**:
> *Penerapan Model Algoritma Decision Tree untuk Proses Klasifikasi Deteksi Transaksi Keuangan Fraud dan Non Fraud pada Sistem E-Commerce*

## Struktur File
- `train_model.py`: Melatih dan mengevaluasi model **Decision Tree** (`Standard` vs `Balanced`) menggunakan `scikit-learn` pada 8 fitur masukan (`Transaction Amount`, `Payment Method`, `Product Category`, `Quantity`, `Customer Age`, `Device Used`, `Account Age Days`, `Transaction Hour`) dan target `Is Fraudulent`.
- `app.py`: Aplikasi web interaktif berbasis **Streamlit** untuk melihat evaluasi (Confusion Matrix, Accuracy, Precision, Recall, F1-Score), simulasi prediksi transaksi tunggal, dan klasifikasi batch CSV.
- `generate_sample_data.py`: Generator dataset sampel 10.000 baris dengan skema 16 kolom dan rasio ketimpangan kelas (~5,01% Fraud, ~94,99% Non-Fraud) identik dengan dataset Kaggle.

## Cara Menjalankan (Lokal)

1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Siapkan dataset:
   - **Opsi A (Dataset Kaggle Asli):** Unduh `Fraudulent_E-Commerce_Transaction_Data.csv` dari Kaggle (`shriyashjagtap/fraudulent-e-commerce-transactions`) dan letakkan di folder ini.
   - **Opsi B (Pengujian Cepat):** Jalankan:
     ```bash
     python generate_sample_data.py
     ```
3. Latih model dan lihat hasil evaluasi:
   ```bash
   python train_model.py
   ```
4. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```
