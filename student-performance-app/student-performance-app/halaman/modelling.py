import streamlit as st
import plotly.express as px
from utils import hero, latih_model

hero("Modelling", "Linear Regression dengan pendekatan OLS dan Manual Gradient Descent")
st.markdown("### 1. Ordinary Least Squares (OLS)")
st.write("OLS merupakan pendekatan Linear Regression yang mencari koefisien dengan meminimalkan jumlah kuadrat selisih antara nilai aktual dan nilai prediksi.")
st.markdown("### 2. Manual Gradient Descent")
st.write("Gradient Descent memperbarui bobot secara bertahap berdasarkan gradien fungsi biaya. Implementasi pada aplikasi menggunakan learning rate 0,01 dan 1.000 iterasi.")
if st.button("Latih kedua model", type="primary"):
    st.session_state["model_dilatih"] = True
hasil = latih_model()
st.success("Model sudah dilatih menggunakan data latih.")
a, b = st.columns(2)
a.metric("Jumlah data latih", len(hasil["X_train"])); b.metric("Jumlah fitur setelah encoding", hasil["preprocessor"].transform(hasil["X_train"].head(1)).shape[1])
fig = px.line(x=list(range(1, len(hasil["riwayat_gd"])+1)), y=hasil["riwayat_gd"], labels={"x":"Iterasi", "y":"MSE pada data latih"}, title="Perubahan MSE selama Gradient Descent")
st.plotly_chart(fig, use_container_width=True)
st.caption("Grafik menunjukkan perubahan nilai fungsi biaya selama proses pembaruan bobot pada data latih.")
