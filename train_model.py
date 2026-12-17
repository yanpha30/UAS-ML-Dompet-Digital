import re
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# 1. Load & bersihkan data
df = pd.read_excel("dataset_aplikasi_dompet_digital.xlsx", sheet_name="Dataset_Ulasan")
df = df.dropna(subset=["komentar", "sentimen"]).copy()
df["komentar"] = df["komentar"].astype(str).str.strip()
df = df[df["komentar"] != ""].drop_duplicates(subset=["komentar", "sentimen"]).copy()

def clean_text(text):
    text = str(text).replace("\xa0", " ").lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

df["komentar_clean"] = df["komentar"].apply(clean_text)
df = df[df["komentar_clean"] != ""].drop_duplicates(subset=["komentar_clean", "sentimen"]).copy()

# 2. Label encoding, split 80:20, TF-IDF
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(df["sentimen"])

X_train, X_test, y_train, y_test = train_test_split(
    df["komentar_clean"],
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 3. Latih StackingClassifier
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

print("Sedang melatih model Stacking...")
stacking_model.fit(X_train_tfidf, y_train)

y_pred = stacking_model.predict(X_test_tfidf)
print("Selesai! Accuracy data uji:", round(accuracy_score(y_test, y_pred), 4))

# 4. Simpan ulang 3 file .pkl di lingkungan Python laptop
joblib.dump(stacking_model, "stacking_dompet_digital_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer_stacking.pkl")
joblib.dump(label_encoder, "label_encoder_stacking.pkl")
print("3 file .pkl berhasil diperbarui!")