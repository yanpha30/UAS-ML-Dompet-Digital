import os
import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from wordcloud import WordCloud

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(
    page_title="Analisis Sentimen Aplikasi Dompet Digital",
    page_icon="📊",
    layout="wide"
)

# =============================
# FUNGSI PREPROCESSING (SAMA DENGAN NOTEBOOK TUGAS 8)
# =============================
def clean_text(text):
    text = str(text)
    text = text.replace("\xa0", " ")
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =============================
# FUNGSI LATIH MODEL OTOMATIS (FALLBACK JIKA .PKL BEDA VERSI)
# =============================
def train_fallback_model(dataset_path="dataset_aplikasi_dompet_digital.xlsx"):
    df = pd.read_excel(dataset_path, sheet_name="Dataset_Ulasan")
    df = df.dropna(subset=["komentar", "sentimen"]).copy()
    df["komentar"] = df["komentar"].astype(str).str.strip()
    df = df[df["komentar"] != ""].drop_duplicates(subset=["komentar", "sentimen"]).copy()

    df["komentar_clean"] = df["komentar"].apply(clean_text)
    df = df[df["komentar_clean"] != ""].drop_duplicates(subset=["komentar_clean", "sentimen"]).copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(df["sentimen"])

    X_train, _, y_train, _ = train_test_split(
        df["komentar_clean"],
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)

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
    return stacking_model, vectorizer, label_encoder

# =============================
# LOAD MODEL, TF-IDF & ENCODER (AMAN UNTUK LOKAL & CLOUD)
# =============================
@st.cache_resource(show_spinner="Menyiapkan model Stacking Ensemble...")
def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "stacking_dompet_digital_model.pkl")
    tfidf_path = os.path.join(base_dir, "tfidf_vectorizer_stacking.pkl")
    encoder_path = os.path.join(base_dir, "label_encoder_stacking.pkl")
    dataset_path = os.path.join(base_dir, "dataset_aplikasi_dompet_digital.xlsx")

    # 1. Coba muat file .pkl terlebih dahulu
    try:
        model = joblib.load(model_path)
        tfidf = joblib.load(tfidf_path)
        label_encoder = joblib.load(encoder_path)

        # Validasi cepat untuk memastikan tidak ada error versi sklearn/xgboost saat prediksi
        sample_vec = tfidf.transform(["pembayaran qris lancar"])
        _ = model.predict(sample_vec)
        return model, tfidf, label_encoder
    except Exception:
        # 2. Jika .pkl tidak kompatibel antar OS/versi Python/sklearn, latih otomatis di server
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(
                "File .pkl tidak kompatibel dengan server dan dataset "
                "'dataset_aplikasi_dompet_digital.xlsx' tidak ditemukan."
            )
        return train_fallback_model(dataset_path)

try:
    model, tfidf, label_encoder = load_artifacts()
except Exception as e:
    st.error(f"Gagal memuat atau melatih model: {e}")
    st.stop()

# =============================
# STREAMLIT UI
# =============================
st.title("📊 Analisis Sentimen Ulasan Aplikasi Dompet Digital")
st.caption("Metode: Stacking Ensemble Learning (MultinomialNB, Random Forest, SVM, XGBoost + Logistic Regression)")

tab_batch, tab_single = st.tabs([
    "📂 Prediksi Dataset (.xlsx)",
    "✍️ Prediksi Satu Ulasan"
])

# -----------------------------
# TAB 1: UPLOAD EXCEL (SEPERTI CONTOH DOSEN)
# -----------------------------
with tab_batch:
    st.subheader("📂 Input Dataset Ulasan Aplikasi Dompet Digital")
    uploaded_file = st.file_uploader("Upload file .xlsx", type=["xlsx"])

    if uploaded_file is not None:
        xls = pd.ExcelFile(uploaded_file)
        default_sheet_idx = (
            xls.sheet_names.index("Dataset_Ulasan")
            if "Dataset_Ulasan" in xls.sheet_names
            else 0
        )
        selected_sheet = st.selectbox(
            "Pilih Sheet",
            xls.sheet_names,
            index=default_sheet_idx
        )
        df = pd.read_excel(uploaded_file, sheet_name=selected_sheet)

        st.write("### 📌 Data Awal")
        st.dataframe(df.head(50), use_container_width=True)

        # Deteksi otomatis kolom komentar
        default_col_idx = 0
        for candidate in ["komentar", "Komentar", "Ulasan", "ulasan"]:
            if candidate in df.columns:
                default_col_idx = list(df.columns).index(candidate)
                break

        text_col = st.selectbox(
            "Pilih kolom teks ulasan/komentar:",
            df.columns.tolist(),
            index=default_col_idx
        )

        if st.button("🔍 Proses & Prediksi", type="primary"):
            hasil_df = df.copy()
            hasil_df = hasil_df.dropna(subset=[text_col]).reset_index(drop=True)

            # Preprocessing
            hasil_df["komentar_clean"] = hasil_df[text_col].apply(clean_text)

            # TF-IDF & Prediksi
            X_tfidf = tfidf.transform(hasil_df["komentar_clean"])
            y_pred = model.predict(X_tfidf)

            hasil_df["Label_Prediksi"] = y_pred
            hasil_df["Sentimen_Prediksi"] = label_encoder.inverse_transform(y_pred)

            st.write("### ✅ Hasil Prediksi")
            st.dataframe(hasil_df, use_container_width=True)

            # =============================
            # STATISTIK SENTIMEN
            # =============================
            st.write("### 📊 Distribusi Sentimen Ulasan Aplikasi Dompet Digital")
            sentiment_count = hasil_df["Sentimen_Prediksi"].value_counts()

            col1, col2, col3 = st.columns(3)
            col1.metric("Positif", int(sentiment_count.get("Positif", 0)))
            col2.metric("Netral", int(sentiment_count.get("Netral", 0)))
            col3.metric("Negatif", int(sentiment_count.get("Negatif", 0)))

            st.bar_chart(sentiment_count)

            # =============================
            # WORDCLOUD
            # =============================
            dominant_sentiment = sentiment_count.idxmax()
            st.write(f"### ☁️ WordCloud Sentimen Dominan ({dominant_sentiment})")

            text_data = " ".join(
                hasil_df[hasil_df["Sentimen_Prediksi"] == dominant_sentiment]["komentar_clean"]
            )

            if text_data.strip() != "":
                wordcloud = WordCloud(
                    width=800,
                    height=400,
                    background_color="white"
                ).generate(text_data)

                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
            else:
                st.warning("Tidak cukup kata untuk membuat WordCloud.")

            # =============================
            # REKOMENDASI
            # =============================
            st.write("### 💡 Rekomendasi")

            if dominant_sentiment == "Positif":
                st.success(
                    """
                    Mayoritas pengguna memberikan sentimen **Positif** 😊  
                    👉 Rekomendasi:
                    - Pertahankan stabilitas fitur utama (QRIS, transfer bank, tarik tunai, dan bayar tagihan)
                    - Jaga kecepatan verifikasi OTP dan promo cashback yang diminati pengguna
                    - Terus lakukan pembaruan berkala tanpa menurunkan performa aplikasi
                    """
                )
            elif dominant_sentiment == "Netral":
                st.info(
                    """
                    Mayoritas pengguna memberikan sentimen **Netral** 😐  
                    👉 Rekomendasi:
                    - Tingkatkan kenyamanan antarmuka (UI/UX) dan kecepatan respons aplikasi
                    - Berikan fitur atau promo tambahan agar pengalaman pengguna lebih berkesan
                    - Perbaiki kendala minor yang masih sering dikeluhkan pada ulasan campuran
                    """
                )
            elif dominant_sentiment == "Negatif":
                st.error(
                    """
                    Mayoritas pengguna memberikan sentimen **Negatif** 😞  
                    👉 Rekomendasi:
                    - Prioritaskan perbaikan gangguan transaksi, pending saldo, dan error saat update
                    - Evaluasi performa server pada jam sibuk serta keandalan layanan QRIS dan OTP
                    - Tingkatkan kecepatan dan kualitas respons layanan pelanggan (Customer Service)
                    """
                )

            # =============================
            # DOWNLOAD HASIL
            # =============================
            csv_data = hasil_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Hasil Prediksi (.csv)",
                data=csv_data,
                file_name="hasil_prediksi_dompet_digital.csv",
                mime="text/csv"
            )

# -----------------------------
# TAB 2: INPUT SATU ULASAN (UNTUK DEMO)
# -----------------------------
with tab_single:
    st.subheader("✍️ Uji Prediksi Satu Komentar")
    input_text = st.text_area(
        "Masukkan teks ulasan aplikasi dompet digital:",
        placeholder="Contoh: Pembayaran QRIS lancar banget, proses cepat dan tidak ada kendala."
    )

    if st.button("Prediksi Sentimen"):
        if input_text.strip() == "":
            st.warning("Silakan masukkan komentar terlebih dahulu.")
        else:
            cleaned = clean_text(input_text)
            vec = tfidf.transform([cleaned])
            pred_idx = model.predict(vec)[0]
            pred_label = label_encoder.inverse_transform([pred_idx])[0]

            st.write(f"**Teks setelah cleaning:** `{cleaned}`")

            if pred_label == "Positif":
                st.success(f"Hasil Prediksi Sentimen: **{pred_label}** 😊")
            elif pred_label == "Netral":
                st.info(f"Hasil Prediksi Sentimen: **{pred_label}** 😐")
            else:
                st.error(f"Hasil Prediksi Sentimen: **{pred_label}** 😞")

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vec)[0]
                proba_df = pd.DataFrame({
                    "Sentimen": label_encoder.classes_,
                    "Probabilitas (%)": (proba * 100).round(2)
                })
                st.write("**Detail Probabilitas:**")
                st.dataframe(proba_df, use_container_width=True, hide_index=True)
