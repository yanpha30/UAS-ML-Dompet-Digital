📊 Analisis Sentimen Ulasan Aplikasi Dompet Digital

Proyek UAS Mata Kuliah Machine Learning — Program Studi Informatika, Fakultas Sains dan Teknologi, Universitas Samudra (2026).

Aplikasi ini melakukan klasifikasi sentimen ulasan pengguna aplikasi dompet digital ke dalam tiga kelas (Positif, Netral, dan Negatif) menggunakan metode Stacking Ensemble Learning dengan ekstraksi fitur TF-IDF dan penanganan ketidakseimbangan kelas Class Weight Balanced, serta dilengkapi antarmuka web interaktif berbasis Streamlit.

👥 Identitas Tim

Yana Putra Hamdalah — NIM: 240504079

Ariel Rizky Ardiansyah — NIM: 240504082

Unit / Kelompok: Unit 03

Dosen Pengampu: M. Khairul Anam, S.Kom., M.Kom.

🧠 Metodologi & Arsitektur Model

Dataset: dataset_aplikasi_dompet_digital.xlsx (sheet Dataset_Ulasan) berisi 1.000 ulasan aplikasi dompet digital (520 Positif, 320 Negatif, 160 Netral).

Preprocessing Teks: Pembersihan karakter non-breaking space, case folding, penghapusan URL, mention (@), hashtag (#), tanda baca/simbol, dan perapian spasi.

Pembagian Data: Stratified Train-Test Split 80:20 (800 data latih, 200 data uji).

Ekstraksi Fitur: TfidfVectorizer(max_features=5000) (di-fit hanya pada data latih untuk mencegah data leakage).

Model Stacking Ensemble (cv=5):

Base Learners:

Multinomial Naive Bayes (MultinomialNB)

Random Forest (RandomForestClassifier, n_estimators=200, class_weight='balanced')

Support Vector Machine (SVC, kernel='linear', probability=True, class_weight='balanced')

XGBoost (XGBClassifier, eval_metric='mlogloss')

Meta-Learner: Logistic Regression (LogisticRegression, max_iter=1000)

📈 Ringkasan Performa Model

Accuracy: 99,50% (199 benar dari 200 data uji)

F1-Score (Macro): 0,9933

F1-Score (Weighted): 0,9950

✨ Fitur Aplikasi Web (app.py)

Tab Prediksi Dataset (.xlsx):

Unggah file Excel dan pilih sheet serta kolom ulasan secara fleksibel.

Menampilkan tabel hasil prediksi, ringkasan metrik jumlah sentimen, dan diagram batang distribusi sentimen.

Visualisasi WordCloud berdasarkan sentimen dominan.

Rekomendasi otomatis sesuai sentimen mayoritas.

Tombol unduh hasil prediksi dalam format .csv.

Tab Prediksi Satu Ulasan:

Pengujian komentar tunggal secara real-time lengkap dengan hasil teks bersih dan detail probabilitas tiap kelas sentimen.

📁 Struktur Folder Proyek

UAS-ML-Dompet-Digital/
├── app.py                                 # Aplikasi web interaktif Streamlit
├── train_model.py                         # Skrip pelatihan & penyimpanan model (.pkl) lokal
├── Dompet_Digital_Stacking_Ensemble.ipynb # Notebook eksperimen & evaluasi (Google Colab)
├── dataset_aplikasi_dompet_digital.xlsx   # Dataset ulasan aplikasi dompet digital
├── requirements.txt                       # Daftar dependensi pustaka Python
├── stacking_dompet_digital_model.pkl      # Model Stacking Ensemble tersimpan
├── tfidf_vectorizer_stacking.pkl          # TF-IDF Vectorizer tersimpan
├── label_encoder_stacking.pkl             # LabelEncoder tersimpan
└── README.md                              # Dokumentasi proyek


🚀 Cara Menjalankan Secara Lokal

Clone repositori ini:

git clone https://github.com/[username-github-anda]/UAS-ML-Dompet-Digital.git
cd UAS-ML-Dompet-Digital


Instal pustaka yang dibutuhkan:

python -m pip install -r requirements.txt


(Opsional) Latih ulang model jika terjadi perbedaan versi library/OS:

python train_model.py


Jalankan aplikasi web Streamlit:

python -m streamlit run app.py


Buka browser dan akses alamat lokal yang muncul (default: http://localhost:8501).