import streamlit as st
from utils import hero, latih_model

hero("Kesimpulan & Saran", "Ringkasan proses dan hasil pengembangan aplikasi")
h = latih_model()
terbaik = h["hasil"].sort_values("MSE").iloc[0]
st.markdown("### Kesimpulan")
st.write("Aplikasi ini menerapkan tahapan Machine Learning mulai dari eksplorasi data, preprocessing, pelatihan model, hingga evaluasi dan prediksi nilai akhir siswa. Dua pendekatan yang dibandingkan adalah Linear Regression OLS dan Manual Gradient Descent.")
st.write(f"Berdasarkan pengujian pada data uji, model dengan MSE lebih rendah pada proses ini adalah **{terbaik['Model']}**, dengan MSE sebesar **{terbaik['MSE']:.4f}**.")
st.markdown("### Saran")
st.markdown("- Menguji model dengan pembagian data dan konfigurasi parameter yang berbeda.\n- Menambahkan validasi silang untuk memperoleh gambaran performa yang lebih stabil.\n- Mengembangkan aplikasi dengan dataset yang lebih beragam.\n- Menggunakan hasil prediksi sebagai informasi pendukung, bukan satu-satunya dasar penilaian siswa.")
st.caption("Hasil evaluasi dihitung otomatis berdasarkan dataset dan konfigurasi pada aplikasi.")
