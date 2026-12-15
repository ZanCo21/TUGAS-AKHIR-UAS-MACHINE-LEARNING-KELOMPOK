import streamlit as st
import plotly.express as px
from utils import hero, muat_data

hero("Eksplorasi Data (EDA)", "Mengenali distribusi nilai dan hubungan antarvariabel")
df = muat_data()
st.markdown("### Distribusi Nilai Akhir (G3)")
fig = px.histogram(df, x="G3", nbins=21, title="Distribusi nilai akhir siswa", labels={"G3": "Nilai akhir (G3)"})
st.plotly_chart(fig, use_container_width=True)
a, b, c = st.columns(3)
a.metric("Rata-rata G3", f"{df.G3.mean():.2f}"); b.metric("Median G3", f"{df.G3.median():.2f}"); c.metric("Standar deviasi", f"{df.G3.std():.2f}")
st.markdown("### Hubungan Nilai G1, G2, dan G3")
fig2 = px.scatter(df, x="G1", y="G3", color="studytime", title="Hubungan G1 dengan G3", labels={"G1":"Nilai periode pertama", "G3":"Nilai akhir", "studytime":"Waktu belajar"})
st.plotly_chart(fig2, use_container_width=True)
fig3 = px.scatter(df, x="G2", y="G3", color="studytime", title="Hubungan G2 dengan G3", labels={"G2":"Nilai periode kedua", "G3":"Nilai akhir"})
st.plotly_chart(fig3, use_container_width=True)
st.markdown("### Korelasi Fitur Numerik")
num = df.select_dtypes(include="number")
fig4 = px.imshow(num.corr(), text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Heatmap korelasi")
st.plotly_chart(fig4, use_container_width=True)
st.markdown("### Nilai Akhir berdasarkan Waktu Belajar")
fig5 = px.box(df, x="studytime", y="G3", points="outliers", labels={"studytime":"Waktu belajar mingguan", "G3":"Nilai akhir"})
st.plotly_chart(fig5, use_container_width=True)
st.caption("Korelasi menunjukkan hubungan statistik, bukan bukti bahwa satu variabel menyebabkan perubahan variabel lain.")
