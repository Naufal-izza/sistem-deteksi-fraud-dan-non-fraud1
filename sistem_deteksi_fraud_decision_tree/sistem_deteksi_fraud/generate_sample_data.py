"""
generate_sample_data.py
Membuat dataset sampel (10.000 baris) dengan struktur 16 kolom dan distribusi kelas
tidak seimbang (~5,01% Fraud, ~94,99% Non-Fraud) yang identik dengan dataset
Fraudulent E-Commerce Transaction Data (Kaggle) untuk pengujian cepat.
"""

import numpy as np
import pandas as pd

def generate_dataset(n_rows: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    payment_methods = ["credit card", "debit card", "bank transfer", "PayPal"]
    product_categories = ["electronics", "clothing", "home & garden", "toys & games", "health & beauty"]
    devices = ["mobile", "desktop", "tablet"]

    # Target imbalance ~5.01% Fraud sesuai laporan
    is_fraud = rng.choice([0, 1], size=n_rows, p=[0.9499, 0.0501])

    amounts = np.where(
        is_fraud == 1,
        rng.gamma(shape=3.2, scale=140.0, size=n_rows) + 120.0,
        rng.gamma(shape=2.0, scale=65.0, size=n_rows) + 12.0,
    )
    amounts = np.round(np.clip(amounts, 5.0, 2500.0), 2)

    account_age = np.where(
        is_fraud == 1,
        rng.integers(1, 60, size=n_rows),
        rng.integers(30, 365, size=n_rows),
    )

    tx_hour = np.where(
        is_fraud == 1,
        rng.choice([0, 1, 2, 3, 4, 22, 23, 14, 15], size=n_rows, p=[0.16, 0.16, 0.16, 0.14, 0.10, 0.10, 0.10, 0.04, 0.04]),
        rng.integers(0, 24, size=n_rows),
    )

    quantity = np.where(
        is_fraud == 1,
        rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.10, 0.15, 0.25, 0.25, 0.25]),
        rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.45, 0.30, 0.15, 0.07, 0.03]),
    )

    customer_age = np.where(
        is_fraud == 1,
        rng.integers(18, 42, size=n_rows),
        rng.integers(18, 68, size=n_rows),
    )

    pm = rng.choice(payment_methods, size=n_rows, p=[0.35, 0.25, 0.20, 0.20])
    pc = np.where(
        is_fraud == 1,
        rng.choice(product_categories, size=n_rows, p=[0.45, 0.15, 0.15, 0.15, 0.10]),
        rng.choice(product_categories, size=n_rows, p=[0.20, 0.25, 0.20, 0.15, 0.20]),
    )
    dev = rng.choice(devices, size=n_rows, p=[0.45, 0.35, 0.20])

    df = pd.DataFrame({
        "Transaction ID": [f"TX-{100000 + i}" for i in range(n_rows)],
        "Customer ID": [f"CUST-{rng.integers(1000, 9999)}" for _ in range(n_rows)],
        "Transaction Amount": amounts,
        "Transaction Date": pd.date_range("2025-01-01", periods=n_rows, freq="min").astype(str),
        "Payment Method": pm,
        "Product Category": pc,
        "Quantity": quantity,
        "Customer Age": customer_age,
        "Customer Location": rng.choice(["Jakarta", "Bandung", "Surabaya", "Tangerang", "Medan"], size=n_rows),
        "Device Used": dev,
        "IP Address": [f"192.168.{rng.integers(1,254)}.{rng.integers(1,254)}" for _ in range(n_rows)],
        "Shipping Address": ["Alamat Pengiriman" for _ in range(n_rows)],
        "Billing Address": ["Alamat Tagihan" for _ in range(n_rows)],
        "Is Fraudulent": is_fraud,
        "Account Age Days": account_age,
        "Transaction Hour": tx_hour,
    })
    return df


if __name__ == "__main__":
    df = generate_dataset(10000)
    out_file = "sample_ecommerce_transactions.csv"
    df.to_csv(out_file, index=False)
    fraud_n = int((df["Is Fraudulent"] == 1).sum())
    print(f"Berhasil membuat '{out_file}' ({len(df):,} baris | Fraud: {fraud_n} / {fraud_n/len(df)*100:.2f}%).")
