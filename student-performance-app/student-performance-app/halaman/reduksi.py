
import streamlit as st
import plotly.express as px

from utils import hero, latih_model

hero(
    "Reduksi Fitur",
    "Memilih fitur yang paling relevan untuk memprediksi nilai akhir siswa"
)

# Menjalankan atau mengambil hasil pelatihan yang tersimpan di cache
hasil = latih_model()

# ==========================================
# 1. PENJELASAN METODE
# ==========================================

st.markdown("### Metode Reduksi Fitur")

st.write("""
Aplikasi menggunakan metode SelectKBest dengan fungsi skor
f_regression untuk memilih fitur yang memiliki hubungan
statistik dengan target nilai akhir siswa (G3).

Metode ini melakukan seleksi fitur berdasarkan skor F.
Fitur dengan skor lebih tinggi diprioritaskan untuk digunakan
dalam proses pemodelan.
""")

st.info(
    "Reduksi dilakukan setelah preprocessing dan hanya "
    "dipelajari menggunakan data training untuk mencegah data leakage."
)

# ==========================================
# 2. PERBANDINGAN JUMLAH FITUR
# ==========================================

st.markdown("### Perbandingan Jumlah Fitur")

a, b, c = st.columns(3)

a.metric(
    "Fitur Sebelum Reduksi",
    hasil["jumlah_fitur_awal"]
)

b.metric(
    "Fitur Setelah Reduksi",
    hasil["jumlah_fitur_terpilih"]
)

persentase = (
    hasil["jumlah_fitur_terpilih"]
    / hasil["jumlah_fitur_awal"]
) * 100

c.metric(
    "Fitur Dipertahankan",
    f"{persentase:.1f}%"
)

# ==========================================
# 3. VISUALISASI PERBANDINGAN
# ==========================================

st.markdown("### Visualisasi Reduksi Fitur")

data_jumlah = {
    "Tahapan": [
        "Sebelum Reduksi",
        "Setelah Reduksi"
    ],
    "Jumlah Fitur": [
        hasil["jumlah_fitur_awal"],
        hasil["jumlah_fitur_terpilih"]
    ]
}

fig = px.bar(
    data_jumlah,
    x="Tahapan",
    y="Jumlah Fitur",
    text="Jumlah Fitur",
    title="Jumlah Fitur Sebelum dan Setelah Reduksi"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# 4. DAFTAR FITUR TERPILIH
# ==========================================

st.markdown("### Fitur yang Dipertahankan")

tabel = hasil["tabel_fitur"]

terpilih = tabel[
    tabel["Status"] == "Terpilih"
].copy()

st.dataframe(
    terpilih,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# 5. SKOR SELURUH FITUR
# ==========================================

with st.expander("Lihat seluruh skor fitur"):

    st.dataframe(
        tabel,
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 6. KESIMPULAN
# ==========================================

st.markdown("### Kesimpulan Reduksi Fitur")

st.write(
    f"Dari {hasil['jumlah_fitur_awal']} fitur hasil preprocessing, "
    f"sebanyak {hasil['jumlah_fitur_terpilih']} fitur dipilih "
    f"menggunakan SelectKBest. Fitur tersebut selanjutnya digunakan "
    f"untuk melatih model Linear Regression OLS dan Manual "
    f"Gradient Descent."
)
