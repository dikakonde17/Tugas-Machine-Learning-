"""Melatih ulang 3 model dengan hyperparameter terbaik hasil GridSearchCV di notebook.
Menyimpan models/*.pkl, model_jantung.pkl (terbaik), dan metrik.json.
Jalankan: python train.py"""
import ast, json, os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = os.path.dirname(os.path.abspath(__file__))
FITUR = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
         'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']


def add_features(d):
    d = d.copy()
    d['usia_kelompok'] = pd.cut(d['age'], bins=[0, 40, 55, 65, 150], right=False, labels=[0, 1, 2, 3]).astype(float)
    d['chol_tinggi'] = (d['chol'] >= 240).astype(float).where(d['chol'].notna())
    d['tekanan_tinggi'] = (d['trestbps'] >= 140).astype(float).where(d['trestbps'].notna())
    d['hr_ratio'] = d['thalach'] / (220 - d['age'])
    return d


def pipe(clf, scale=True):
    langkah = [('imp', SimpleImputer(strategy='median'))]
    if scale:
        langkah.append(('sc', StandardScaler()))
    return Pipeline(langkah + [('clf', clf)])


df = pd.read_csv(os.path.join(BASE, 'data', 'heart.csv')).drop_duplicates().reset_index(drop=True)
df['Outcome'] = 1 - df['target']
df = df.drop(columns='target')
df.loc[df['ca'] == 4, 'ca'] = np.nan
df.loc[df['thal'] == 0, 'thal'] = np.nan
X, y = df[FITUR], df['Outcome']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_tr, X_te = add_features(X_tr), add_features(X_te)

lama = json.load(open(os.path.join(BASE, 'metrik.json')))
param = {n: ast.literal_eval(v['param']) for n, v in lama['metrik'].items()}
model = {
    'Logistic Regression': pipe(LogisticRegression(max_iter=2000, class_weight='balanced')),
    'Random Forest': pipe(RandomForestClassifier(random_state=42, class_weight='balanced'), scale=False),
    'SVM (RBF)': pipe(SVC(probability=True, random_state=42, class_weight='balanced')),
}
os.makedirs(os.path.join(BASE, 'models'), exist_ok=True)
metrik = {}
for nama, est in model.items():
    est.set_params(**param[nama]).fit(X_tr, y_train := y_tr)
    yp, pr = est.predict(X_te), est.predict_proba(X_te)[:, 1]
    metrik[nama] = {'akurasi': accuracy_score(y_te, yp), 'precision': precision_score(y_te, yp),
                    'recall': recall_score(y_te, yp), 'f1': f1_score(y_te, yp),
                    'roc_auc': roc_auc_score(y_te, pr), 'param': str(param[nama])}
    joblib.dump(est, os.path.join(BASE, 'models', nama.split()[0].lower() + '.pkl'))
    print(f"{nama:20s} recall={metrik[nama]['recall']:.4f} f1={metrik[nama]['f1']:.4f} auc={metrik[nama]['roc_auc']:.4f}")

terbaik = max(metrik, key=lambda n: (metrik[n]['recall'], metrik[n]['f1']))
joblib.dump(model[terbaik], os.path.join(BASE, 'model_jantung.pkl'))
json.dump({'terbaik': terbaik, 'metrik': metrik, 'n_data': len(df)}, open(os.path.join(BASE, 'metrik.json'), 'w'), indent=2)
print('Model terbaik:', terbaik)
