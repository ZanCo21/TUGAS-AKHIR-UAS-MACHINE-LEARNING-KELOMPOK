
import streamlit as st
import pandas as pd

from utils import hero, muat_data, daftar_kolom, latih_model

# ==========================================
# JUDUL HALAMAN
# ==========================================

hero(
    "Preprocessing",
    "Menyiapkan fitur numerik dan kategorikal sebelum pemodelan"
)

# ==========================================
# 1. INFORMASI DATASET
# ==========================================

df = muat_data()

st.markdown("### Informasi Dataset")

a, b, c = st.columns(3)

a.metric("Jumlah Data", len(df))
b.metric("Jumlah Kolom", len(df.columns))
c.metric("Target Prediksi", "G3")

with st.expander("Lihat 5 data pertama"):
    st.dataframe(df.head(), use_container_width=True)

# ==========================================
# 2. PEMERIKSAAN DATA
# ==========================================

st.markdown("### Pemeriksaan Data")

a, b = st.columns(2)

with a:
    st.metric(
        "Missing Value",
        int(df.isnull().sum().sum())
    )

with b:
    st.metric(
        "Data Duplikat",
        int(df.duplicated().sum())
    )

# ==========================================
# 3. PEMBAGIAN JENIS FITUR
# ==========================================

numerik, kategorikal = daftar_kolom()

st.markdown("### Pembagian Jenis Fitur")

a, b = st.columns(2)

a.metric("Fitur Numerik", len(numerik))
b.metric("Fitur Kategorikal", len(kategorikal))

with st.expander("Lihat daftar fitur numerik"):
    st.write(", ".join(numerik))

with st.expander("Lihat daftar fitur kategorikal"):
    st.write(", ".join(kategorikal))

# ==========================================
# 4. TAHAPAN PREPROCESSING
# ==========================================

st.markdown("### Tahapan Preprocessing")

st.markdown("""
1. **Memisahkan fitur dan target:** seluruh kolom selain G3
   menjadi fitur (X), sedangkan G3 menjadi target (y).

2. **Membagi data:** data dibagi menjadi 80% data latih
   dan 20% data uji.

3. **Fitur numerik:** nilai kosong diisi menggunakan median,
   kemudian dilakukan StandardScaler.

4. **Fitur kategorikal:** nilai kosong diisi menggunakan modus,
   kemudian diubah dengan One-Hot Encoding.

5. **Mencegah data leakage:** preprocessor hanya di-*fit*
   pada data latih, kemudian diterapkan pada data uji.
""")

# ==========================================
# 5. MENJALANKAN PREPROCESSING
# ==========================================

st.divider()

st.markdown("### Jalankan Preprocessing")

st.write(
    "Klik tombol berikut untuk menjalankan preprocessing "
    "sekaligus melatih model OLS dan Manual Gradient Descent."
)

if st.button(
    "Jalankan preprocessing dan pelatihan",
    type="primary",
    use_container_width=True
):
    with st.spinner("Sedang menjalankan preprocessing dan pelatihan model..."):
        hasil = latih_model()

    st.success("Preprocessing dan pelatihan berhasil dijalankan.")

    # Informasi pembagian data
    st.markdown("### Hasil Pembagian Data")

    a, b = st.columns(2)

    a.metric(
        "Data Training",
        f"{len(hasil['X_train'])} baris"
    )

    b.metric(
        "Data Testing",
        f"{len(hasil['X_test'])} baris"
    )

    # Informasi transformasi
    jumlah_fitur = hasil["preprocessor"].transform(
        hasil["X_train"].head(1)
    ).shape[1]

    st.markdown("### Hasil Transformasi Fitur")

    st.metric(
        "Jumlah Fitur Setelah Encoding",
        jumlah_fitur
    )

    # Ringkasan
    ringkasan = pd.DataFrame({
        "Tahapan": [
            "Jumlah Data Awal",
            "Jumlah Fitur Awal",
            "Data Training",
            "Data Testing",
            "Fitur Setelah Transformasi"
        ],
        "Hasil": [
            len(df),
            len(df.columns) - 1,
            len(hasil["X_train"]),
            len(hasil["X_test"]),
            jumlah_fitur
        ]
    })

    st.dataframe(
        ringkasan,
        use_container_width=True,
        hide_index=True
    )
