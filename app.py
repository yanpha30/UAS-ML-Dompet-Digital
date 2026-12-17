import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from wordcloud import WordCloud

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(
    page_title="Analisis Sentimen Aplikasi Dompet Digital",
    page_icon="📊",
    layout="wide"
)

# =============================
# LOAD MODEL, TF-IDF & ENCODER
# =============================
@st.cache_resource
def load_artifacts():
    model = joblib.load("stacking_dompet_digital_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer_stacking.pkl")
    label_encoder = joblib.load("label_encoder_stacking.pkl")
    return model, tfidf, label_encoder

try:
    model, tfidf, label_encoder = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"File model tidak ditemukan: {e.filename}. "
        "Pastikan file 'stacking_dompet_digital_model.pkl', "
        "'tfidf_vectorizer_stacking.pkl', dan 'label_encoder_stacking.pkl' "
        "berada di folder yang sama dengan app.py."
    )
    st.stop()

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
