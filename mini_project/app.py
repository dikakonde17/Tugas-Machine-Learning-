import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CardioCheck", page_icon="❤️", layout="centered")

BASE = os.path.dirname(os.path.abspath(__file__))
FITUR = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
         'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']


def add_features(d):
    """Harus identik dengan add_features di notebook (hindari train-serve skew)."""
    d = d.copy()
    d['usia_kelompok'] = pd.cut(d['age'], bins=[0, 40, 55, 65, 150], right=False,
                                labels=[0, 1, 2, 3]).astype(float)
    d['chol_tinggi'] = (d['chol'] >= 240).astype(float).where(d['chol'].notna())
    d['tekanan_tinggi'] = (d['trestbps'] >= 140).astype(float).where(d['trestbps'].notna())
    d['hr_ratio'] = d['thalach'] / (220 - d['age'])
    return d


@st.cache_resource
def muat_model():
    return joblib.load(os.path.join(BASE, 'model_jantung.pkl'))


@st.cache_data
def muat_metrik():
    with open(os.path.join(BASE, 'metrik.json')) as f:
        return json.load(f)


def prediksi(data: dict):
    d = pd.DataFrame([data])[FITUR]
    d = add_features(d)
    proba = float(muat_model().predict_proba(d)[0, 1])
    return proba


st.title("❤️ CardioCheck")
st.caption("Skrining risiko penyakit jantung berbasis Machine Learning (dataset Heart Disease Cleveland, UCI).")
st.warning("Aplikasi ini hanya untuk pembelajaran dan skrining awal. **Bukan** pengganti diagnosis dokter.")

tab_prediksi, tab_model = st.tabs(["Prediksi", "Tentang Model"])

with tab_prediksi:
    st.subheader("Data Pasien")
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Usia (tahun)", 20, 90, 54)
        sex = st.radio("Jenis kelamin", [1, 0], format_func=lambda v: "Laki-laki" if v == 1 else "Perempuan", horizontal=True)
        cp = st.selectbox("Tipe nyeri dada (kode 0-3 sesuai dataset)", [0, 1, 2, 3])
        trestbps = st.slider("Tekanan darah istirahat (mmHg)", 80, 220, 130)
        chol = st.slider("Kolesterol (mg/dL)", 100, 600, 245)
        fbs = st.radio("Gula darah puasa > 120 mg/dL", [0, 1], format_func=lambda v: "Ya" if v else "Tidak", horizontal=True)
        restecg = st.selectbox("Hasil EKG istirahat", [0, 1, 2],
                               format_func=lambda v: {0: "0 - Normal", 1: "1 - Kelainan gelombang ST-T",
                                                      2: "2 - Hipertrofi ventrikel kiri"}[v])
    with c2:
        thalach = st.slider("Detak jantung maksimum", 60, 220, 150)
        exang = st.radio("Angina saat olahraga", [0, 1], format_func=lambda v: "Ya" if v else "Tidak", horizontal=True)
        oldpeak = st.slider("Depresi ST (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope = st.selectbox("Kemiringan segmen ST (kode 0-2 sesuai dataset)", [0, 1, 2], index=1)
        ca = st.selectbox("Jumlah pembuluh utama (fluoroskopi)", [0, 1, 2, 3])
        thal = st.selectbox("Hasil tes thalassemia (kode 1-3 sesuai dataset)", [1, 2, 3], index=1)

    if st.button("Prediksi", type="primary", width='stretch'):
        proba = prediksi({'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
                          'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
                          'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal})
        st.divider()
        st.metric("Probabilitas penyakit jantung", f"{proba:.1%}")
        st.progress(min(max(proba, 0.0), 1.0))
        if proba >= 0.5:
            st.error("⚠️ **Risiko tinggi.** Disarankan pemeriksaan lanjutan ke dokter/kardiolog.")
        else:
            st.success("✅ **Risiko rendah** menurut model. Tetap jaga pola hidup sehat dan periksa berkala.")

with tab_model:
    m = muat_metrik()
    st.subheader("Model yang dipakai")
    st.write(f"Model terbaik: **{m['terbaik']}** (dilatih dari {m['n_data']} pasien).")
    st.write("Dipilih berdasarkan **recall** tertinggi, lalu F1, karena pada skrining medis pasien sakit "
             "yang tidak terdeteksi (false negative) lebih berbahaya daripada salah alarm.")
    tabel = pd.DataFrame(m['metrik']).T.drop(columns='param')
    tabel.columns = ['Akurasi', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    st.dataframe(tabel.round(4), width='stretch')
    st.caption("Evaluasi pada 20% data test (61 pasien), jumlah kecil sehingga angka bisa berubah bila split berbeda.")
