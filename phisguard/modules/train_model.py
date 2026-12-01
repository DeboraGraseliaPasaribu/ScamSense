from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# lokasi proyek

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "data" / "raw" / "p1_text_chat_id_real.csv"
)

MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "classifier_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# membaca dataset

print("=" * 60)
print("PHISHGUARD - MODEL TRAINING")
print("=" * 60)

df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")

# Menggunakan teks yang sudah dibersihkan
df = df.dropna(subset=["text_clean", "is_scam"]).copy()

df["text_clean"] = df["text_clean"].astype(str).str.strip()

# Menghapus teks kosong
df = df[df["text_clean"] != ""]

# Memastikan label berupa angka 0 dan 1
df["is_scam"] = pd.to_numeric(
    df["is_scam"], errors="coerce"
)

df = df.dropna(subset=["is_scam"])
df["is_scam"] = df["is_scam"].astype(int)

df = df[df["is_scam"].isin([0, 1])]

X = df["text_clean"]
y = df["is_scam"]

print("\nJumlah data:", len(df))
print("Jumlah normal:", int((y == 0).sum()))
print("Jumlah scam:", int((y == 1).sum()))

# membagi dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nData training:", len(X_train))
print("Data testing:", len(X_test))

# membuat pipeline model

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        MultinomialNB(alpha=1.0)
    )
])

# melatih model

print("\nMelatih model...")

pipeline.fit(X_train, y_train)

print("Training selesai!")

# 6. melakukan prediksi data testing

y_pred = pipeline.predict(X_test)

# error analysis dari prediksi data testing

print("\nMembuat laporan kesalahan prediksi...")

# Menghitung probabilitas scam
scam_index = list(pipeline.classes_).index(1)

scam_probabilities = pipeline.predict_proba(X_test)[
    :, scam_index
]

# Membuat tabel hasil prediksi
prediction_results = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual_label": y_test.to_numpy(),
    "predicted_label": y_pred,
    "scam_probability": scam_probabilities
})

# Mengambil False Negative
false_negatives = prediction_results[
    (prediction_results["actual_label"] == 1) &
    (prediction_results["predicted_label"] == 0)
]

# Mengambil False Positive
false_positives = prediction_results[
    (prediction_results["actual_label"] == 0) &
    (prediction_results["predicted_label"] == 1)
]

# Membuat folder laporan
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Menyimpan laporan
false_negatives.to_csv(
    REPORT_DIR / "false_negatives.csv",
    index=False,
    encoding="utf-8-sig"
)

false_positives.to_csv(
    REPORT_DIR / "false_positives.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Jumlah False Negative:", len(false_negatives))
print("Jumlah False Positive:", len(false_positives))

print("\nLaporan kesalahan berhasil disimpan.")

# evaluasi model

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

matrix = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
)

print("\n" + "=" * 60)
print("HASIL EVALUASI MODEL")
print("=" * 60)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Scam"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(matrix)

# menyimpan model

joblib.dump(pipeline, MODEL_PATH)

print("\nModel berhasil disimpan:", MODEL_PATH)

# menyimpan metadata

metadata = {
    "model_name": "PhishGuard",
    "algorithm": "Multinomial Naive Bayes",
    "feature_extraction": "TF-IDF",
    "dataset": "p1_text_chat_id_real.csv",
    "total_data": len(df),
    "training_data": len(X_train),
    "testing_data": len(X_test),
    "random_state": 42,
    "test_size": 0.20,
    "labels": {
        "0": "Normal",
        "1": "Scam"
    },
    "metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    },
    "confusion_matrix": matrix.tolist()
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)

print("Metadata berhasil disimpan:", METADATA_PATH)

print("\n" + "=" * 60)
print("PROSES MODEL TRAINING SELESAI")
print("=" * 60)
