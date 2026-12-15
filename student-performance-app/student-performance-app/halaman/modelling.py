import streamlit as st
import plotly.express as px

from utils import hero, latih_model, simpan_model, MODEL_PATH

hero("Modelling", "Linear Regression dengan pendekatan OLS dan Manual Gradient Descent")

st.markdown("### 1. Ordinary Least Squares (OLS)")
st.write(
    "OLS merupakan pendekatan Linear Regression yang mencari koefisien "
    "dengan meminimalkan jumlah kuadrat selisih antara nilai aktual dan prediksi."
)

st.markdown("### 2. Manual Gradient Descent")
st.write(
    "Gradient Descent memperbarui bobot secara bertahap berdasarkan gradien "
    "fungsi biaya Mean Squared Error. Konfigurasi yang digunakan adalah "
    "learning rate 0,01 dan 1.000 iterasi."
)

st.info(
    "Kedua model menggunakan pembagian data dan hasil preprocessing yang sama "
    "agar perbandingan dilakukan secara adil."
)

if st.button("Latih kedua model dan simpan", type="primary"):
    with st.spinner("Melatih OLS dan Manual Gradient Descent..."):
        hasil = latih_model()
        lokasi = simpan_model(hasil)
    st.session_state["model_dilatih"] = True
    st.session_state["hasil_model"] = hasil
    st.success(f"Kedua model berhasil dilatih dan disimpan di {lokasi.relative_to(lokasi.parents[1])}.")

hasil = st.session_state.get("hasil_model") if st.session_state.get("model_dilatih") else None
if hasil is None:
    st.warning("Model belum dilatih dari halaman ini. Klik tombol di atas untuk memulai pelatihan dan menyimpan model.")
else:
    st.markdown("### Ringkasan Pelatihan")
    a, b, c = st.columns(3)
    a.metric("Data latih", len(hasil["X_train"]))
    b.metric("Data uji", len(hasil["X_test"]))
    c.metric("Fitur setelah encoding", hasil["preprocessor"].transform(hasil["X_train"].head(1)).shape[1])

    st.markdown("### Grafik Perubahan MSE")
    fig = px.line(
        x=list(range(1, len(hasil["riwayat_gd"]) + 1)),
        y=hasil["riwayat_gd"],
        labels={"x": "Iterasi", "y": "MSE pada data latih"},
        title="Perubahan MSE selama Gradient Descent",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Grafik memperlihatkan perubahan fungsi biaya selama pembaruan bobot pada data latih.")

    st.markdown("### Status Penyimpanan Model")
    if MODEL_PATH.exists():
        st.success("Model OLS, bobot Gradient Descent, dan preprocessor sudah tersimpan.")
    else:
        st.warning("File model belum ditemukan.")