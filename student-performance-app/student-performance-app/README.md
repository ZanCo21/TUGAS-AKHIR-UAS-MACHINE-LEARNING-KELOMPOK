# Student Performance Prediction - Streamlit

Aplikasi prediksi nilai akhir siswa (G3) menggunakan dataset Student Performance mata pelajaran Matematika.

## Struktur
- `app.py`: navigasi multi-halaman mengikuti pola project WDBC.
- `utils.py`: tema, pemuatan dataset, preprocessing, OLS, Manual Gradient Descent, metrik, dan prediksi.
- `halaman/`: halaman Beranda, Dataset, EDA, Preprocessing, Modelling, Evaluasi, Prediksi, Prediksi Massal, Kesimpulan.
- `data/student-mat.csv`: dataset yang perlu diletakkan pengguna.

## Menjalankan secara lokal
1. Letakkan file `student-mat.csv` di folder `data/`.
2. Buka terminal pada folder project.
3. Buat environment (opsional), lalu install dependensi:
   `pip install -r requirements.txt`
4. Jalankan:
   `streamlit run app.py`

## Deployment gratis
Unggah seluruh folder project ke repository GitHub. Pada Streamlit Community Cloud, pilih repository, branch, dan file utama `app.py`. Pastikan `data/student-mat.csv` ikut terunggah ke repository.

## Catatan metodologi
- Target: `G3`.
- Fitur: seluruh kolom selain `G3`, termasuk `G1` dan `G2`.
- Split: 80% data latih dan 20% data uji dengan random_state 42.
- Numerik: imputasi median dan StandardScaler.
- Kategorikal: imputasi modus dan One-Hot Encoding.
- Model: Linear Regression (OLS) dan Manual Gradient Descent (learning rate 0,01; 1.000 iterasi).
- Metrik utama: MSE; RMSE, MAE, dan R² ditampilkan sebagai metrik tambahan.
