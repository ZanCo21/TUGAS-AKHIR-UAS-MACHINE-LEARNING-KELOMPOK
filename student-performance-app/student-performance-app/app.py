"""Aplikasi Prediksi Nilai Akhir Siswa (Student Performance) - Streamlit."""
import streamlit as st

st.set_page_config(
    page_title="Prediksi Nilai Siswa",
    page_icon=":material/school:",
    layout="wide",
)

from utils import pasang_tema  # harus setelah set_page_config

pasang_tema()

halaman = {
    "Pengantar": [
        st.Page("halaman/beranda.py", title="Beranda", icon=":material/home:", default=True),
        st.Page("halaman/dataset.py", title="Tentang Dataset", icon=":material/database:"),
        st.Page("halaman/eda.py", title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page(
        "halaman/preprocessing.py",
        title="Preprocessing",
        icon=":material/tune:"
    ),
        st.Page(
        "halaman/reduksi.py",
        title="Reduksi Fitur",
        icon=":material/filter_alt:"
    ),
        st.Page(
        "halaman/modelling.py",
        title="Modelling",
        icon=":material/model_training:"
    ),
        st.Page(
        "halaman/evaluasi.py",
        title="Evaluasi Model",
        icon=":material/analytics:"
    ),
    ],
    "Penerapan": [
        st.Page("halaman/prediksi.py", title="Prediksi Satu Siswa", icon=":material/person_search:"),
        st.Page("halaman/massal.py", title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page("halaman/kesimpulan.py", title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
}

nav = st.navigation(halaman)
with st.sidebar:
    st.caption("Tugas Machine Learning\nPrediksi Nilai Akhir Siswa")
    st.markdown("---")

    st.markdown("**Disusun oleh:**")
    st.markdown("**Kelompok 4 Student Performance**")

    st.markdown("""
    1. Bagas Saadih (241011400812)
    2. Bima Satria Wibawa (241011402723)
    3. Fauzan Alghifari (241011402430)
    """)

    st.markdown("---")
    st.markdown("**Dataset**  \nStudent Performance - Mathematics")
    st.caption("Target prediksi: G3")
nav.run()
