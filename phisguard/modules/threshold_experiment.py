
from pathlib import Path
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# 1. LOKASI DATASET DAN LAPORAN
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "data" / "raw" / "p1_text_chat_id_real.csv"
)

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. MEMBACA DATASET
# ==========================================

print("=" * 60)
print("PHISHGUARD - THRESHOLD EXPERIMENT")
print("=" * 60)

df = pd.read_csv(
    DATASET_PATH,
    encoding="utf-8-sig"
)

df = df.dropna(
    subset=["text_clean", "is_scam"]
).copy()

df["text_clean"] = df["text_clean"].astype(str).str.strip()

df["is_scam"] = pd.to_numeric(
    df["is_scam"],
    errors="coerce"
)

df = df.dropna(subset=["is_scam"])

df = df[df["text_clean"] != ""].copy()

df["is_scam"] = df["is_scam"].astype(int)

df = df[df["is_scam"].isin([0, 1])]

X = df["text_clean"]
y = df["is_scam"]

print("\nTotal dataset:", len(df))


# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", len(X_train))
print("Testing data:", len(X_test))


# ==========================================
# 4. MEMBUAT MODEL KANDIDAT
# ==========================================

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


# ==========================================
# 5. CROSS-VALIDATION TRAINING
# ==========================================

print("\nMenjalankan cross-validation...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Menghasilkan probabilitas out-of-fold.
# Setiap data training diprediksi oleh model
# yang tidak dilatih menggunakan data tersebut.

oof_probabilities = cross_val_predict(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)

# Menentukan posisi kelas Scam
class_index = list(sorted(y_train.unique())).index(1)

print("Posisi kelas Scam:", class_index)

oof_scam_probability = oof_probabilities[:, class_index]


# ==========================================
# 6. MELATIH MODEL PADA SELURUH TRAINING DATA
# ==========================================

print("\nMelatih model kandidat...")

pipeline.fit(X_train, y_train)

print("Model kandidat berhasil dilatih.")


# ==========================================
# 7. MENENTUKAN THRESHOLD DARI TRAINING
# ==========================================

thresholds = [0.50, 0.40, 0.30, 0.20]

validation_results = []

for threshold in thresholds:

    validation_pred = (
        oof_scam_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        validation_pred,
        labels=[0, 1]
    ).ravel()

    validation_results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_train, validation_pred
        ),
        "precision": precision_score(
            y_train, validation_pred, zero_division=0
        ),
        "recall": recall_score(
            y_train, validation_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_train, validation_pred, zero_division=0
        ),
        "false_positive": int(fp),
        "false_negative": int(fn)
    })


# ==========================================
# 8. PENGUJIAN PADA DATA TESTING
# ==========================================

print("\nMenguji threshold pada data testing...")

test_probabilities = pipeline.predict_proba(X_test)

test_scam_probability = test_probabilities[:, class_index]

test_results = []

for threshold in thresholds:

    test_pred = (
        test_scam_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_pred,
        labels=[0, 1]
    ).ravel()

    test_results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_test, test_pred
        ),
        "precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, test_pred, zero_division=0
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    })


# ==========================================
# 9. MENAMPILKAN HASIL EKSPERIMEN
# ==========================================

validation_df = pd.DataFrame(validation_results)
test_df = pd.DataFrame(test_results)

print("\n" + "=" * 60)
print("HASIL VALIDASI TRAINING")
print("=" * 60)

print(
    validation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 60)
print("HASIL TESTING")
print("=" * 60)

print(
    test_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==========================================
# 10. MENYIMPAN LAPORAN
# ==========================================

validation_df.to_csv(
    REPORT_DIR / "threshold_validation.csv",
    index=False
)

test_df.to_csv(
    REPORT_DIR / "threshold_test_results.csv",
    index=False
)

print("\nLaporan berhasil disimpan:")
print(REPORT_DIR / "threshold_validation.csv")
print(REPORT_DIR / "threshold_test_results.csv")

print("\n" + "=" * 60)
print("THRESHOLD EXPERIMENT SELESAI")
print("=" * 60)
