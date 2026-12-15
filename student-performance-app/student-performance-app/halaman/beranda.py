import streamlit as st
from utils import hero, kotak, muat_data

hero("Student Performance Prediction", "Aplikasi prediksi nilai akhir siswa menggunakan Machine Learning")
st.markdown("### Gambaran Proyek")
st.write("Aplikasi ini menggunakan dataset Student Performance mata pelajaran Matematika (*student-mat.csv*) untuk mempelajari karakteristik siswa dan memperkirakan nilai akhir melalui variabel G3.")
df = muat_data()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah siswa", f"{len(df):,}".replace(",", "."))
c2.metric("Jumlah kolom", len(df.columns))
c3.metric("Target", "G3")
c4.metric("Rentang nilai", f"{df.G3.min()}–{df.G3.max()}")
kotak("<b>Tujuan:</b> melakukan EDA, preprocessing, membangun model Linear Regression dengan pendekatan OLS dan Manual Gradient Descent, mengevaluasi model menggunakan MSE, serta menyediakan fitur prediksi nilai akhir siswa.")
st.markdown("### Alur Machine Learning")
st.markdown("1. Memahami dataset dan karakteristik setiap fitur.\n2. Melakukan eksplorasi data (EDA).\n3. Melakukan preprocessing pada fitur numerik dan kategorikal.\n4. Melatih model OLS dan Manual Gradient Descent.\n5. Membandingkan hasil evaluasi dan menggunakan model untuk prediksi.")
st.caption("Catatan: G1 dan G2 termasuk fitur input. Karena itu, prediksi G3 dilakukan ketika nilai periode sebelumnya sudah tersedia.")
