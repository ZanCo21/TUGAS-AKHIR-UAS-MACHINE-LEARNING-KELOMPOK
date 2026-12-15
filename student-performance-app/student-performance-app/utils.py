"""Fungsi bersama aplikasi Student Performance."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "student-mat.csv"
TARGET = "G3"
RANDOM_STATE = 42

# Warna utama mudah diganti di bagian ini.
WARNA_AKSES = "#2878A8"
WARNA_GRADIEN = "#244A73"


def pasang_tema():
    st.markdown(f"""
    <style>
    .block-container {{padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px;}}
    h1 {{letter-spacing: -0.5px;}}
    [data-testid="stMetric"] {{background: rgba(128,128,128,.08); border:1px solid rgba(128,128,128,.2);
      border-left:5px solid {WARNA_AKSES}; padding:.8rem 1rem; border-radius:10px;}}
    .hero {{padding:2rem; border-radius:16px; margin-bottom:1.2rem;
      background:linear-gradient(135deg,{WARNA_AKSES} 0%,{WARNA_GRADIEN} 100%); color:white;}}
    .hero h1 {{color:white; margin:0 0 .3rem 0;}}
    .hero p {{color:rgba(255,255,255,.93); margin:0; font-size:1.05rem;}}
    .kotak {{border:1px solid rgba(128,128,128,.25); background:rgba(128,128,128,.07);
      border-radius:10px; padding:.9rem 1.1rem; margin:.5rem 0 1rem 0;}}
    .kotak.info {{border-left:5px solid {WARNA_AKSES};}}
    </style>""", unsafe_allow_html=True)


def hero(judul, subjudul):
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{subjudul}</p></div>', unsafe_allow_html=True)


def kotak(isi):
    st.markdown(f'<div class="kotak info">{isi}</div>', unsafe_allow_html=True)


def fmt(x, d=3):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")





@st.cache_data
def muat_data():
    """Membaca dataset; file CSV Student Performance memakai pemisah titik koma."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan. Simpan student-mat.csv di folder: {DATA_PATH.parent}"
        )
    return pd.read_csv(DATA_PATH, sep=";")


def pisahkan_fitur_target(df):
    if TARGET not in df.columns:
        raise ValueError("Kolom target G3 tidak ditemukan dalam dataset.")
    X = df.drop(columns=[TARGET]).copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = y.notna()
    return X.loc[valid], y.loc[valid]


def daftar_kolom():
    df = muat_data()
    X, _ = pisahkan_fitur_target(df)
    numerik = X.select_dtypes(include=np.number).columns.tolist()
    kategorikal = X.select_dtypes(exclude=np.number).columns.tolist()
    return numerik, kategorikal


def buat_preprocessor(X):
    numerik = X.select_dtypes(include=np.number).columns.tolist()
    kategorikal = X.select_dtypes(exclude=np.number).columns.tolist()
    proses_num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    proses_kat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numerik", proses_num, numerik),
        ("kategorikal", proses_kat, kategorikal),
    ], remainder="drop")


def gradient_descent(X, y, learning_rate=0.01, n_iter=1000):
    """Regresi linear manual dengan fungsi biaya Mean Squared Error."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    X_bias = np.c_[np.ones((X.shape[0], 1)), X]
    bobot = np.zeros((X_bias.shape[1], 1))
    riwayat = []
    m = len(y)
    for _ in range(n_iter):
        prediksi = X_bias @ bobot
        error = prediksi - y
        gradien = (2 / m) * (X_bias.T @ error)
        bobot -= learning_rate * gradien
        riwayat.append(float(np.mean(error ** 2)))
    return bobot, riwayat


@st.cache_resource(show_spinner="Melatih model OLS dan Manual Gradient Descent...")
def latih_model():
    """Split data, fit preprocessing pada data latih, lalu latih dua model."""
    df = muat_data()
    X, y = pisahkan_fitur_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    preprocessor = buat_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    ols = LinearRegression()
    ols.fit(X_train_t, y_train)
    pred_ols = ols.predict(X_test_t)

    bobot_gd, riwayat = gradient_descent(X_train_t, y_train, learning_rate=0.01, n_iter=1000)
    X_test_bias = np.c_[np.ones((X_test_t.shape[0], 1)), X_test_t]
    pred_gd = (X_test_bias @ bobot_gd).ravel()

    def metrik(y_asli, y_pred):
        return {
            "MSE": mean_squared_error(y_asli, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_asli, y_pred)),
            "MAE": mean_absolute_error(y_asli, y_pred),
            "R2": r2_score(y_asli, y_pred),
        }

    hasil = pd.DataFrame([
        {"Model": "Linear Regression (OLS)", **metrik(y_test, pred_ols)},
        {"Model": "Manual Gradient Descent", **metrik(y_test, pred_gd)},
    ])
    return {
        "preprocessor": preprocessor,
        "ols": ols,
        "bobot_gd": bobot_gd,
        "riwayat_gd": riwayat,
        "hasil": hasil,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "pred_ols": pred_ols,
        "pred_gd": pred_gd,
        "fitur_numerik": X.select_dtypes(include=np.number).columns.tolist(),
        "fitur_kategorikal": X.select_dtypes(exclude=np.number).columns.tolist(),
    }


def prediksi_satu(data_baru, model_nama="OLS"):
    """Memprediksi satu atau beberapa baris data dengan model terpilih."""
    hasil = latih_model()
    X_baru = pd.DataFrame(data_baru)
    X_t = hasil["preprocessor"].transform(X_baru)
    if model_nama == "OLS":
        return hasil["ols"].predict(X_t)
    X_bias = np.c_[np.ones((X_t.shape[0], 1)), X_t]
    return (X_bias @ hasil["bobot_gd"]).ravel()
