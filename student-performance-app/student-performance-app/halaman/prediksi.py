import streamlit as st
import pandas as pd
from utils import hero, muat_data, daftar_kolom, prediksi_satu, TARGET

hero("Prediksi Satu Siswa", "Masukkan karakteristik siswa untuk memperkirakan nilai akhir G3")
df = muat_data(); X = df.drop(columns=[TARGET])
numerik, kategorikal = daftar_kolom()
with st.form("form_prediksi"):
    st.write("Isi nilai fitur siswa berikut. Nilai G1 dan G2 diperlukan karena keduanya menjadi fitur input model.")
    nilai = {}
    kiri, kanan = st.columns(2)
    for i, col in enumerate(X.columns):
        area = kiri if i % 2 == 0 else kanan
        with area:
            if col in numerik:
                minimum = float(X[col].min()); maksimum = float(X[col].max()); tengah = float(X[col].median())
                nilai[col] = st.number_input(col, min_value=minimum, max_value=maksimum, value=tengah, step=1.0)
            else:
                pilihan = sorted(X[col].dropna().astype(str).unique().tolist())
                nilai[col] = st.selectbox(col, pilihan)
    model = st.selectbox("Metode model", ["OLS", "Manual Gradient Descent"])
    kirim = st.form_submit_button("Prediksi nilai G3", type="primary")
if kirim:
    hasil = prediksi_satu(pd.DataFrame([nilai]), model_nama=model)[0]
    st.success(f"Perkiraan nilai akhir (G3): **{hasil:.2f}** dari skala 0–20")
    st.caption("Hasil merupakan estimasi model, bukan nilai resmi siswa.")
