import streamlit as st
from utils import hero, muat_data, daftar_kolom, latih_model

hero("Preprocessing", "Menyiapkan fitur numerik dan kategorikal sebelum pemodelan")
df = muat_data(); numerik, kategorikal = daftar_kolom()
st.markdown("### Pembagian Jenis Fitur")
a, b = st.columns(2)
a.metric("Fitur numerik", len(numerik)); b.metric("Fitur kategorikal", len(kategorikal))
with st.expander("Lihat daftar fitur numerik"):
    st.write(", ".join(numerik))
with st.expander("Lihat daftar fitur kategorikal"):
    st.write(", ".join(kategorikal))
st.markdown("### Tahapan preprocessing")
st.markdown("1. **Memisahkan fitur dan target:** seluruh kolom selain G3 menjadi fitur, sedangkan G3 menjadi target.\n2. **Membagi data:** data dibagi menjadi 80% data latih dan 20% data uji.\n3. **Fitur numerik:** nilai kosong (jika ada) diisi median, kemudian dilakukan StandardScaler.\n4. **Fitur kategorikal:** nilai kosong diisi modus, kemudian diubah dengan One-Hot Encoding.\n5. **Mencegah data leakage:** preprocessor hanya di-*fit* pada data latih, lalu diterapkan pada data uji.")
if st.button("Jalankan preprocessing dan pelatihan", type="primary"):
    hasil = latih_model()
    st.success("Preprocessing dan pelatihan berhasil dijalankan.")
    st.write(f"Data latih: {len(hasil['X_train'])} baris | Data uji: {len(hasil['X_test'])} baris")
    st.write(f"Jumlah fitur setelah encoding: {hasil['preprocessor'].transform(hasil['X_train'].head(1)).shape[1]}")
