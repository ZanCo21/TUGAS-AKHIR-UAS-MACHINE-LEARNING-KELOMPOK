
"""Fungsi bersama aplikasi Student Performance."""

from pathlib import Path
import warnings
import pickle

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression


warnings.filterwarnings("ignore")

# ==========================================
# KONFIGURASI DASAR
# ==========================================

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "student-mat.csv"

TARGET = "G3"
RANDOM_STATE = 42

MODEL_DIR = BASE / "models"
MODEL_PATH = MODEL_DIR / "student_performance.pkl"

WARNA_AKSES = "#2878A8"
WARNA_GRADIEN = "#244A73"


# ==========================================
# TEMA APLIKASI
# ==========================================

def pasang_tema():
    st.markdown(f"""
    <style>
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }}

    h1 {{
        letter-spacing: -0.5px;
    }}

    [data-testid="stMetric"] {{
        background: rgba(128,128,128,.08);
        border: 1px solid rgba(128,128,128,.2);
        border-left: 5px solid {WARNA_AKSES};
        padding: .8rem 1rem;
        border-radius: 10px;
    }}

    .hero {{
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        background: linear-gradient(
            135deg,
            {WARNA_AKSES} 0%,
            {WARNA_GRADIEN} 100%
        );
        color: white;
    }}

    .hero h1 {{
        color: white;
        margin: 0 0 .3rem 0;
    }}

    .hero p {{
        color: rgba(255,255,255,.93);
        margin: 0;
        font-size: 1.05rem;
    }}

    .kotak {{
        border: 1px solid rgba(128,128,128,.25);
        background: rgba(128,128,128,.07);
        border-radius: 10px;
        padding: .9rem 1.1rem;
        margin: .5rem 0 1rem 0;
    }}

    .kotak.info {{
        border-left: 5px solid {WARNA_AKSES};
    }}
    </style>
    """, unsafe_allow_html=True)


def hero(judul, subjudul):
    st.markdown(
        f'<div class="hero"><h1>{judul}</h1>'
        f'<p>{subjudul}</p></div>',
        unsafe_allow_html=True
    )


def kotak(isi):
    st.markdown(
        f'<div class="kotak info">{isi}</div>',
        unsafe_allow_html=True
    )


def fmt(x, d=3):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ==========================================
# MEMUAT DATASET
# ==========================================

@st.cache_data
def muat_data():
    """Membaca dataset Student Performance."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan. Simpan student-mat.csv "
            f"di folder: {DATA_PATH.parent}"
        )

    return pd.read_csv(DATA_PATH, sep=";")


# ==========================================
# MEMISAHKAN FITUR DAN TARGET
# ==========================================

def pisahkan_fitur_target(df):

    if TARGET not in df.columns:
        raise ValueError(
            "Kolom target G3 tidak ditemukan dalam dataset."
        )

    X = df.drop(columns=[TARGET]).copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")

    valid = y.notna()

    return X.loc[valid], y.loc[valid]


def daftar_kolom():

    df = muat_data()
    X, _ = pisahkan_fitur_target(df)

    numerik = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    kategorikal = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    return numerik, kategorikal


# ==========================================
# PREPROCESSING
# ==========================================

def buat_preprocessor(X):

    numerik = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    kategorikal = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    proses_num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    proses_kat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer([
        ("numerik", proses_num, numerik),
        ("kategorikal", proses_kat, kategorikal)
    ], remainder="drop")


# ==========================================
# MANUAL GRADIENT DESCENT
# ==========================================

def gradient_descent(
    X,
    y,
    learning_rate=0.01,
    n_iter=1000
):
    """Regresi linear manual dengan fungsi biaya MSE."""

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    X_bias = np.c_[
        np.ones((X.shape[0], 1)),
        X
    ]

    bobot = np.zeros((X_bias.shape[1], 1))

    riwayat = []
    m = len(y)

    for _ in range(n_iter):

        prediksi = X_bias @ bobot
        error = prediksi - y

        gradien = (2 / m) * (X_bias.T @ error)

        bobot -= learning_rate * gradien

        riwayat.append(
            float(np.mean(error ** 2))
        )

    return bobot, riwayat


# ==========================================
# PREPROCESSING, REDUKSI, DAN PEMODELAN
# ==========================================

@st.cache_resource(
    show_spinner="Melatih model OLS dan Manual Gradient Descent..."
)
def latih_model():
    """Preprocessing, reduksi fitur, dan pelatihan dua model."""

    df = muat_data()
    X, y = pisahkan_fitur_target(df)

    # 1. Membagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    # 2. Preprocessing
    preprocessor = buat_preprocessor(X_train)

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # 3. Reduksi fitur menggunakan SelectKBest
    nama_fitur = preprocessor.get_feature_names_out()

    jumlah_awal = X_train_t.shape[1]
    jumlah_pilihan = min(20, jumlah_awal)

    selector = SelectKBest(
        score_func=f_regression,
        k=jumlah_pilihan
    )

    # Selector dipelajari hanya dari data training
    X_train_reduksi = selector.fit_transform(
        X_train_t,
        y_train
    )

    # Data testing hanya ditransformasikan
    X_test_reduksi = selector.transform(X_test_t)

    fitur_terpilih = nama_fitur[
        selector.get_support()
    ]

    skor_fitur = np.nan_to_num(
        selector.scores_,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    tabel_fitur = pd.DataFrame({
        "Fitur": nama_fitur,
        "Skor F": skor_fitur,
        "Status": np.where(
            selector.get_support(),
            "Terpilih",
            "Tidak Terpilih"
        )
    }).sort_values(
        "Skor F",
        ascending=False
    ).reset_index(drop=True)

    # 4. Pelatihan Linear Regression OLS
    ols = LinearRegression()

    ols.fit(
        X_train_reduksi,
        y_train
    )

    pred_ols = ols.predict(X_test_reduksi)

    # 5. Pelatihan Manual Gradient Descent
    bobot_gd, riwayat = gradient_descent(
        X_train_reduksi,
        y_train,
        learning_rate=0.01,
        n_iter=1000
    )

    X_test_bias = np.c_[
        np.ones((X_test_reduksi.shape[0], 1)),
        X_test_reduksi
    ]

    pred_gd = (
        X_test_bias @ bobot_gd
    ).ravel()

    # 6. Fungsi evaluasi
    def metrik(y_asli, y_pred):

        return {
            "MSE": mean_squared_error(
                y_asli,
                y_pred
            ),
            "RMSE": np.sqrt(
                mean_squared_error(y_asli, y_pred)
            ),
            "MAE": mean_absolute_error(
                y_asli,
                y_pred
            ),
            "R2": r2_score(
                y_asli,
                y_pred
            )
        }

    # 7. Hasil evaluasi kedua model
    hasil = pd.DataFrame([
        {
            "Model": "Linear Regression (OLS)",
            **metrik(y_test, pred_ols)
        },
        {
            "Model": "Manual Gradient Descent",
            **metrik(y_test, pred_gd)
        }
    ])

    # 8. Mengembalikan seluruh hasil
    return {
        "preprocessor": preprocessor,
        "selector": selector,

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

        "jumlah_fitur_awal": jumlah_awal,
        "jumlah_fitur_terpilih": jumlah_pilihan,

        "fitur_terpilih": fitur_terpilih.tolist(),
        "tabel_fitur": tabel_fitur,

        "fitur_numerik": X.select_dtypes(
            include=np.number
        ).columns.tolist(),

        "fitur_kategorikal": X.select_dtypes(
            exclude=np.number
        ).columns.tolist(),

        "kolom_fitur": X.columns.tolist()
    }


# ==========================================
# MENYIMPAN MODEL
# ==========================================

def simpan_model(hasil):
    """Menyimpan model, preprocessor, dan selector."""

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    paket_model = {
        "preprocessor": hasil["preprocessor"],
        "selector": hasil["selector"],

        "ols": hasil["ols"],
        "bobot_gd": hasil["bobot_gd"],

        "fitur_numerik": hasil["fitur_numerik"],
        "fitur_kategorikal": hasil["fitur_kategorikal"],
        "kolom_fitur": hasil["kolom_fitur"]
    }

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(paket_model, file)

    return MODEL_PATH


# ==========================================
# MEMUAT MODEL TERSIMPAN
# ==========================================

def muat_model_tersimpan():
    """Memuat model yang sudah disimpan."""

    if not MODEL_PATH.exists():
        return None

    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


# ==========================================
# PREDIKSI DATA BARU
# ==========================================

def prediksi_satu(data_baru, model_nama="OLS"):
    """Prediksi menggunakan model dan selector tersimpan."""

    paket = muat_model_tersimpan()

    # Jika model belum tersedia, latih dan simpan
    if paket is None:

        hasil = latih_model()

        simpan_model(hasil)

        paket = muat_model_tersimpan()

    # Mengubah input menjadi DataFrame
    X_baru = pd.DataFrame(data_baru)

    # Menyesuaikan kolom dengan data training
    X_baru = X_baru.reindex(
        columns=paket["kolom_fitur"]
    )

    # Preprocessing
    X_t = paket["preprocessor"].transform(X_baru)

    # Reduksi fitur
    X_reduksi = paket["selector"].transform(X_t)

    # Prediksi menggunakan OLS
    if model_nama == "OLS":

        return paket["ols"].predict(X_reduksi)

    # Prediksi menggunakan Manual Gradient Descent
    X_bias = np.c_[
        np.ones((X_reduksi.shape[0], 1)),
        X_reduksi
    ]

    return (
        X_bias @ paket["bobot_gd"]
    ).ravel()
