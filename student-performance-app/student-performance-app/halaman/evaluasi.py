import streamlit as st
import plotly.express as px
from utils import hero, latih_model, fmt

hero("Evaluasi Model", "Membandingkan performa OLS dan Manual Gradient Descent")
h = latih_model()
st.markdown("### Hasil evaluasi pada data uji")
st.dataframe(h["hasil"].style.format({"MSE":"{:.4f}", "RMSE":"{:.4f}", "MAE":"{:.4f}", "R2":"{:.4f}"}), use_container_width=True, hide_index=True)
st.markdown("### Perbandingan MSE")
fig = px.bar(h["hasil"], x="Model", y="MSE", color="Model", text_auto=".4f", title="Mean Squared Error pada data uji")
st.plotly_chart(fig, use_container_width=True)
st.markdown("### Aktual vs Prediksi")
model = st.selectbox("Pilih model", ["OLS", "Manual Gradient Descent"])
pred = h["pred_ols"] if model == "OLS" else h["pred_gd"]
fig2 = px.scatter(x=h["y_test"], y=pred, labels={"x":"Nilai aktual G3", "y":"Nilai prediksi G3"}, title=f"Nilai aktual dan prediksi - {model}")
fig2.add_shape(type="line", x0=0, y0=0, x1=20, y1=20, line=dict(dash="dash"))
st.plotly_chart(fig2, use_container_width=True)
st.info("MSE mengukur rata-rata kuadrat kesalahan prediksi. Semakin kecil MSE, semakin kecil kesalahan kuadrat rata-rata pada data uji. R² ditampilkan sebagai metrik tambahan.")
