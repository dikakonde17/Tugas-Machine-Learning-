import json
import os

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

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


WARNA = {0: '#2ea043', 1: '#cf222e'}
NAMA = {0: 'Sehat', 1: 'Penyakit jantung'}


@st.cache_data
def muat_data():
    """Pembersihan identik dengan notebook: hapus duplikat, balik label, kode tidak valid -> NaN."""
    df = pd.read_csv(os.path.join(BASE, 'data', 'heart.csv')).drop_duplicates().reset_index(drop=True)
    df['Outcome'] = 1 - df['target']
    df = df.drop(columns='target')
    df.loc[df['ca'] == 4, 'ca'] = np.nan
    df.loc[df['thal'] == 0, 'thal'] = np.nan
    return df


@st.cache_data
def data_test():
    df = muat_data()
    X, y = df[FITUR], df['Outcome']
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_te_fe = add_features(X_te)
    proba = muat_model().predict_proba(X_te_fe)[:, 1]
    return y_te.to_numpy(), proba


def fig_distribusi_target(df):
    fig, ax = plt.subplots(figsize=(4, 3.2))
    n = df['Outcome'].value_counts().sort_index()
    ax.bar([NAMA[i] for i in n.index], n.values, color=[WARNA[i] for i in n.index])
    for i, v in enumerate(n.values):
        ax.text(i, v + 1, str(v), ha='center')
    ax.set_ylabel('Jumlah pasien'); ax.set_title('Sebaran Outcome')
    fig.tight_layout(); return fig


def fig_histogram(df, kolom, pasien=None):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for t in (0, 1):
        ax.hist(df.loc[df['Outcome'] == t, kolom].dropna(), bins=18, alpha=0.6,
                color=WARNA[t], label=NAMA[t])
    if pasien is not None:
        ax.axvline(pasien, color='black', linestyle='--', linewidth=2, label='Pasien ini')
    ax.set_xlabel(kolom); ax.set_ylabel('Jumlah'); ax.legend(fontsize=8)
    ax.set_title(f'Distribusi {kolom}')
    fig.tight_layout(); return fig


def fig_korelasi(df):
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f'{corr.iloc[i, j]:.1f}', ha='center', va='center', fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title('Korelasi Antar Fitur & Outcome')
    fig.tight_layout(); return fig


def fig_korelasi_outcome(df):
    c = df.corr()['Outcome'].drop('Outcome').sort_values()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(c.index, c.values, color=['#cf222e' if v > 0 else '#2f81f7' for v in c.values])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title('Korelasi Fitur dengan Outcome'); ax.set_xlabel('Korelasi')
    fig.tight_layout(); return fig


def fig_confusion(y, proba):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay.from_predictions(y, (proba >= 0.5).astype(int), ax=ax, colorbar=False,
                                            display_labels=['Sehat', 'Jantung'])
    ax.set_title('Confusion Matrix (data test)')
    fig.tight_layout(); return fig


def fig_roc(y, proba):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    RocCurveDisplay.from_predictions(y, proba, ax=ax, name='Model terbaik')
    ax.plot([0, 1], [0, 1], 'k--', label='Tebakan acak'); ax.legend(fontsize=8)
    ax.set_title('Kurva ROC (data test)')
    fig.tight_layout(); return fig


def fig_perbandingan_model(m):
    tabel = pd.DataFrame(m['metrik']).T.drop(columns='param').astype(float)
    tabel.columns = ['Akurasi', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    fig, ax = plt.subplots(figsize=(7, 3.6))
    tabel.plot(kind='bar', ax=ax, rot=0, width=0.8)
    ax.set_ylim(0, 1.2); ax.set_ylabel('Skor'); ax.legend(fontsize=7, ncol=5, loc='upper center')
    ax.set_title('Perbandingan Metrik Tiga Model')
    fig.tight_layout(); return fig


def fig_pentingnya_fitur():
    clf = muat_model().named_steps['clf']
    nama = list(add_features(muat_data()[FITUR].head(3)).columns)
    if hasattr(clf, 'coef_'):
        nilai, judul = clf.coef_[0], 'Koefisien model (positif = menaikkan risiko)'
    elif hasattr(clf, 'feature_importances_'):
        nilai, judul = clf.feature_importances_, 'Feature importance'
    else:
        return None
    ser = pd.Series(nilai, index=nama).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.barh(ser.index, ser.values, color=['#cf222e' if v > 0 else '#2f81f7' for v in ser.values])
    ax.axvline(0, color='black', linewidth=0.8); ax.set_title(judul, fontsize=10)
    fig.tight_layout(); return fig


def fig_gauge(proba):
    fig, ax = plt.subplots(figsize=(6, 1.3))
    ax.barh([0], [1], color='#e6edf3', height=0.5)
    ax.barh([0], [proba], color='#cf222e' if proba >= 0.5 else '#2ea043', height=0.5)
    ax.axvline(0.5, color='black', linestyle=':', linewidth=1)
    ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); return fig


FILE_MODEL = {'Logistic Regression': 'logistic.pkl', 'Random Forest': 'random.pkl', 'SVM (RBF)': 'svm.pkl'}


@st.cache_resource
def muat_semua_model():
    return {n: joblib.load(os.path.join(BASE, 'models', f)) for n, f in FILE_MODEL.items()}


@st.cache_data
def prediksi_test_semua():
    df = muat_data()
    X, y = df[FITUR], df['Outcome']
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_te = add_features(X_te)
    return y_te.to_numpy(), {n: m.predict_proba(X_te)[:, 1] for n, m in muat_semua_model().items()}


def fig_confusion_semua(y, hasil):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (nama, p) in zip(axes, hasil.items()):
        yp = (p >= 0.5).astype(int)
        ConfusionMatrixDisplay.from_predictions(y, yp, ax=ax, colorbar=False, display_labels=['Sehat', 'Jantung'])
        rec = ((yp == 1) & (y == 1)).sum() / (y == 1).sum()
        ax.set_title(f'{nama}\nRecall={rec:.3f}', fontsize=10)
    fig.tight_layout(); return fig


def fig_roc_semua(y, hasil):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for nama, p in hasil.items():
        RocCurveDisplay.from_predictions(y, p, ax=ax, name=nama)
    ax.plot([0, 1], [0, 1], 'k--', label='Tebakan acak'); ax.legend(fontsize=8)
    ax.set_title('Kurva ROC Tiga Model (data test)')
    fig.tight_layout(); return fig


def fig_boxplot(df):
    kolom = ['trestbps', 'chol', 'thalach', 'oldpeak']
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, k in zip(axes, kolom):
        ax.boxplot([df.loc[df['Outcome'] == t, k].dropna() for t in (0, 1)], tick_labels=['Sehat', 'Jantung'])
        ax.set_title(k)
    fig.suptitle('Boxplot untuk melihat outlier', fontsize=10)
    fig.tight_layout(); return fig


def fig_risiko_kategori(df, kolom, judul):
    r = df.groupby(kolom)['Outcome'].mean() * 100
    n = df.groupby(kolom).size()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar([str(int(i)) for i in r.index], r.values, color='#cf222e')
    for i, (v, c) in enumerate(zip(r.values, n.values)):
        ax.text(i, v + 1, f'{v:.0f}%\n(n={c})', ha='center', fontsize=7)
    ax.set_ylim(0, 115); ax.set_ylabel('% penyakit jantung'); ax.set_xlabel(kolom); ax.set_title(judul, fontsize=10)
    fig.tight_layout(); return fig


st.title("❤️ CardioCheck")
st.caption("Skrining risiko penyakit jantung berbasis Machine Learning (dataset Heart Disease Cleveland, UCI).")
st.warning("Aplikasi ini hanya untuk pembelajaran dan skrining awal. **Bukan** pengganti diagnosis dokter.")

tab_prediksi, tab_data, tab_model = st.tabs(["Prediksi", "Data & EDA", "Performa Model"])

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
        st.pyplot(fig_gauge(proba))
        if proba >= 0.5:
            st.error("⚠️ **Risiko tinggi.** Disarankan pemeriksaan lanjutan ke dokter/kardiolog.")
        else:
            st.success("✅ **Risiko rendah** menurut model. Tetap jaga pola hidup sehat dan periksa berkala.")

        st.subheader("Posisi pasien dibanding data pasien lain")
        st.caption("Garis putus-putus hitam = nilai pasien ini; hijau = pasien sehat; merah = pasien jantung pada dataset.")
        df_ref = muat_data()
        g1, g2, g3 = st.columns(3)
        g1.pyplot(fig_histogram(df_ref, 'thalach', thalach))
        g2.pyplot(fig_histogram(df_ref, 'oldpeak', oldpeak))
        g3.pyplot(fig_histogram(df_ref, 'age', age))

with tab_data:
    df = muat_data()
    st.subheader("Ringkasan Dataset")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jumlah pasien", len(df))
    k2.metric("Jumlah fitur", len(FITUR))
    k3.metric("Penyakit jantung", f"{(df['Outcome'] == 1).mean():.1%}")
    k4.metric("Data hilang", int(df.isnull().sum().sum()))

    st.markdown("**Cuplikan data** (Outcome: 1 = penyakit jantung, 0 = sehat)")
    st.dataframe(df, height=260, width='stretch')
    st.markdown("**Statistik deskriptif**")
    st.dataframe(df.describe().T.round(2), width='stretch')

    st.subheader("Eksplorasi Data (EDA)")
    e1, e2 = st.columns(2)
    e1.pyplot(fig_distribusi_target(df))
    e2.pyplot(fig_korelasi_outcome(df))

    opsi = [f for f in FITUR if df[f].nunique() > 3]
    pilih = st.selectbox("Lihat distribusi fitur:", opsi, index=opsi.index('thalach'))
    st.pyplot(fig_histogram(df, pilih))
    st.pyplot(fig_boxplot(df))
    st.markdown("**Persentase penyakit jantung per kategori**")
    r1, r2, r3 = st.columns(3)
    r1.pyplot(fig_risiko_kategori(df, 'cp', 'Per tipe nyeri dada (cp)'))
    r2.pyplot(fig_risiko_kategori(df, 'sex', 'Per jenis kelamin (1 = laki-laki)'))
    r3.pyplot(fig_risiko_kategori(df.dropna(subset=['ca']), 'ca', 'Per jumlah pembuluh (ca)'))
    st.pyplot(fig_korelasi(df))
    st.caption("Fitur dengan korelasi tertinggi terhadap Outcome adalah ca, exang, cp, oldpeak, dan thalach.")

with tab_model:
    m = muat_metrik()
    st.subheader("Model yang dipakai")
    st.write(f"Model terbaik: **{m['terbaik']}** (dilatih dari {m['n_data']} pasien).")
    st.write("Dipilih berdasarkan **recall** tertinggi, lalu F1, karena pada skrining medis pasien sakit "
             "yang tidak terdeteksi (false negative) lebih berbahaya daripada salah alarm.")
    tabel = pd.DataFrame(m['metrik']).T.drop(columns='param')
    tabel.columns = ['Akurasi', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    st.dataframe(tabel.astype(float).round(4), width='stretch')
    st.pyplot(fig_perbandingan_model(m))

    y_te, hasil_p = prediksi_test_semua()
    st.markdown("**Confusion matrix ketiga model (data test)**")
    st.pyplot(fig_confusion_semua(y_te, hasil_p))
    st.pyplot(fig_roc_semua(y_te, hasil_p))

    fig_imp = fig_pentingnya_fitur()
    if fig_imp is not None:
        st.pyplot(fig_imp)
    st.caption("Evaluasi pada 20% data test (61 pasien), jumlah kecil sehingga angka bisa berubah bila split berbeda.")
