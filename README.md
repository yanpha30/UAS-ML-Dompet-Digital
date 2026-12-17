# 📊 Analisis Sentimen Ulasan Aplikasi Dompet Digital

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-189FDD?style=for-the-badge)](https://xgboost.readthedocs.io/)

Proyek UAS Mata Kuliah **Machine Learning** — Program Studi Informatika, Fakultas Sains dan Teknologi, **Universitas Samudra (2026)**.

Aplikasi ini mengklasifikasikan sentimen ulasan pengguna aplikasi dompet digital ke dalam tiga kelas (**Positif**, **Netral**, dan **Negatif**) menggunakan metode **Stacking Ensemble Learning** dengan ekstraksi fitur **TF-IDF** dan penanganan ketidakseimbangan kelas **Class Weight Balanced**, serta dilengkapi antarmuka web interaktif berbasis **Streamlit**.

---

## 👥 Identitas Tim

| Nama | NIM | Unit / Kelompok | Dosen Pengampu |
| :--- | :---: | :---: | :--- |
| **Yana Putra Hamdalah** | `240504079` | Unit 03 | M. Khairul Anam, S.Kom., M.Kom. |
| **Ariel Rizky Ardiansyah** | `240504082` | Unit 03 | M. Khairul Anam, S.Kom., M.Kom. |

---

## 🔄 Alur Sistem (Pipeline)

```mermaid
flowchart LR
    A[Dataset Excel<br/>1.000 Ulasan] --> B[Text Cleaning<br/>Lower, Regex]
    B --> C[Stratified Split<br/>80% Train / 20% Test]
    C --> D[TF-IDF Vectorizer<br/>max_features=5000]
    D --> E[Stacking Ensemble<br/>NB + RF + SVM + XGB]
    E --> F[Meta-Learner<br/>Logistic Regression]
    F --> G[Streamlit Web App<br/>Batch .xlsx & Single Text]
```

---

## 💻 Cuplikan Kode Inti

### 1. Pembersihan Teks (`clean_text`)
Menghapus karakter non-breaking space, URL, mention (`@`), hashtag (`#`), emoji, serta tanda baca non-alfanumerik agar teks seragam sebelum masuk ke TF-IDF.

```python
import re

def clean_text(text):
    text = str(text).replace("\xa0", " ").lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
```

### 2. Arsitektur Model Stacking Ensemble
Menggabungkan empat algoritma dasar (*base learners*) dengan `cv=5` dan *meta-learner* `LogisticRegression`. Ketidakseimbangan kelas (52% Positif, 32% Negatif, 16% Netral) ditangani menggunakan `class_weight="balanced"`.

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

estimators = [
    ("nb", MultinomialNB()),
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
    ("svm", SVC(kernel="linear", probability=True, random_state=42, class_weight="balanced")),
    ("xgb", XGBClassifier(eval_metric="mlogloss", random_state=42))
]

stacking_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=5
)
stacking_model.fit(X_train_tfidf, y_train)
```

---

## 📈 Hasil Evaluasi Model

Pengujian dilakukan pada **200 data uji** (*stratified split* 80:20) tanpa *data leakage* (TF-IDF di-*fit* hanya pada 800 data latih):

| Model Klasifikasi | Accuracy | Precision (W) | Recall (W) | F1-Score (W) | F1-Macro |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | 81,00% | 0,7874 | 0,8100 | 0,7882 | 0,6938 |
| Random Forest (Balanced) | 94,00% | 0,9410 | 0,9400 | 0,9373 | 0,9146 |
| Gradient Boosting / XGBoost | 96,50% | 0,9650 | 0,9650 | 0,9642 | 0,9510 |
| SVM Linear (Balanced) | 99,00% | 0,9903 | 0,9900 | 0,9899 | 0,9841 |
| **Stacking Ensemble (Final)** | **99,50%** | **0,9952** | **0,9950** | **0,9950** | **0,9933** |

---

## ✨ Fitur Aplikasi Web (`app.py`)

* **📂 Prediksi Dataset (`.xlsx`):** Unggah file Excel, pilih sheet & kolom komentar, lihat tabel hasil prediksi, metrik jumlah sentimen, diagram batang, **WordCloud** sentimen dominan, rekomendasi otomatis, dan tombol unduh hasil (`.csv`).
* **✍️ Prediksi Satu Ulasan:** Pengujian komentar tunggal secara *real-time* lengkap dengan hasil teks bersih dan detail probabilitas (%) untuk setiap kelas sentimen.
* **🛡️ Auto-Fallback Model:** Jika file `.pkl` mengalami perbedaan versi pustaka antar OS (Windows/Linux) saat *deploy* di Streamlit Cloud, aplikasi otomatis melatih ulang model dari dataset dan menyimpannya di *cache* (`@st.cache_resource`).

---

## 📁 Struktur Repositori

```text
UAS-ML-Dompet-Digital/
├── app.py                                 # Aplikasi web interaktif Streamlit
├── train_model.py                         # Skrip pelatihan & penyimpanan model (.pkl) lokal
├── Dompet_Digital_Stacking_Ensemble.ipynb # Notebook eksperimen & evaluasi (Google Colab)
├── dataset_aplikasi_dompet_digital.xlsx   # Dataset ulasan aplikasi dompet digital (1.000 data)
├── requirements.txt                       # Daftar dependensi pustaka Python
├── stacking_dompet_digital_model.pkl      # Model Stacking Ensemble tersimpan
├── tfidf_vectorizer_stacking.pkl          # TF-IDF Vectorizer tersimpan
├── label_encoder_stacking.pkl             # LabelEncoder tersimpan
└── README.md                              # Dokumentasi proyek
```

---

## 🚀 Cara Menjalankan Secara Lokal

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/yanpha30/UAS-ML-Dompet-Digital.git
   cd UAS-ML-Dompet-Digital
   ```

2. **Instal pustaka yang dibutuhkan:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. *(Opsional)* **Latih ulang model jika terjadi perbedaan versi library/OS:**
   ```bash
   python train_model.py
   ```

4. **Jalankan aplikasi web Streamlit:**
   ```bash
   python -m streamlit run app.py
   ```
   Akses aplikasi melalui browser pada alamat `http://localhost:8501`.
