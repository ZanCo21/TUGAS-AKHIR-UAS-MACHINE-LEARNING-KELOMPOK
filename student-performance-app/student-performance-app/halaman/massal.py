import streamlit as st
import pandas as pd
from utils import hero, muat_data, prediksi_satu, TARGET

hero("Prediksi Massal (CSV)", "Prediksi nilai akhir untuk beberapa siswa sekaligus")
df = muat_data(); kolom_fitur = [c for c in df.columns if c != TARGET]
st.write("Unggah file CSV yang berisi kolom fitur yang sama dengan dataset student-mat.csv. Kolom G3 tidak perlu disertakan.")
with st.expander("Lihat contoh format kolom"):
    st.code(",".join(kolom_fitur), language="text")
file = st.file_uploader("Pilih file CSV", type=["csv"])
model = st.selectbox("Metode model", ["OLS", "Manual Gradient Descent"])
if file:
    try:
        data = pd.read_csv(file, sep=None, engine="python")
        if TARGET in data.columns:
            data = data.drop(columns=[TARGET])
        kurang = [c for c in kolom_fitur if c not in data.columns]
        if kurang:
            st.error("Kolom berikut belum tersedia: " + ", ".join(kurang))
        else:
            data = data[kolom_fitur]
            st.dataframe(data.head(), use_container_width=True)
            if st.button("Proses prediksi", type="primary"):
                data["Prediksi_G3"] = prediksi_satu(data, model_nama=model)
                st.dataframe(data, use_container_width=True)
                st.download_button("Unduh hasil prediksi", data.to_csv(index=False).encode("utf-8-sig"), "hasil_prediksi_g3.csv", "text/csv")
    except Exception as e:
        st.error(f"File tidak dapat dibaca: {e}")
