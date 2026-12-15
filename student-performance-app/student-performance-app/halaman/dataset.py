import streamlit as st
import pandas as pd
from utils import hero, muat_data, TARGET

hero("Tentang Dataset", "Informasi umum dan struktur dataset Student Performance")
df = muat_data()
a, b, c = st.columns(3)
a.metric("Jumlah baris", len(df)); b.metric("Jumlah kolom", len(df.columns)); c.metric("Data duplikat", int(df.duplicated().sum()))
st.markdown("### Pratinjau Data")
st.dataframe(df.head(10), use_container_width=True)
st.markdown("### Informasi Kolom")
info = pd.DataFrame({"Kolom": df.columns, "Tipe Data": df.dtypes.astype(str).values,
                     "Missing Value": df.isna().sum().values,
                     "Jumlah Nilai Unik": df.nunique().values})
st.dataframe(info, use_container_width=True, hide_index=True)
st.markdown("### Statistik Deskriptif")
st.dataframe(df.describe(include="all").T, use_container_width=True)
st.info(f"Variabel target adalah **{TARGET}**, yaitu nilai akhir siswa pada skala 0–20. Dataset ini berisi data siswa mata pelajaran Matematika.")
