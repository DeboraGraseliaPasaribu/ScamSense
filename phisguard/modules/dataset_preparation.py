from pathlib import Path
import pandas as pd

# menentukan lokasi dataset

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "data" / "raw" / "p1_text_chat_id_real.csv"
)

# membaca dataset

def load_dataset():

    print("=" * 60)
    print("PHISHGUARD - DATASET PREPARATION")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print("\nERROR: Dataset tidak ditemukan!")
        print("Lokasi yang dicari:", DATASET_PATH)
        return None

    encodings = ["utf-8-sig", "utf-8", "latin1"]

    for encoding in encodings:
        try:
            df = pd.read_csv(
                DATASET_PATH,
                encoding=encoding,
                low_memory=False
            )

            print("\nDataset berhasil dibaca!")
            print("Encoding:", encoding)

            return df

        except UnicodeDecodeError:
            continue

    print("\nERROR: Dataset gagal dibaca.")
    return None

# audit struktur dataset

def audit_structure(df):

    print("\n" + "=" * 60)
    print("A. AUDIT STRUKTUR DATASET")
    print("=" * 60)

    print("Jumlah baris :", len(df))
    print("Jumlah kolom :", len(df.columns))

    print("\nNama kolom:")

    for column in df.columns:
        print("-", column)

    print("\nInformasi tipe data:")
    print(df.dtypes)

    print("\nLima data pertama:")
    print(df.head().to_string(index=False))

# audit missing values

def audit_missing_values(df):

    print("\n" + "=" * 60)
    print("B. AUDIT MISSING VALUES")
    print("=" * 60)

    missing = df.isnull().sum()

    print(missing.to_string())

    print("\nTotal missing values:",
          int(missing.sum()))

# audit aplikasi

def audit_duplicates(df):

    print("\n" + "=" * 60)
    print("C. AUDIT DUPLIKASI")
    print("=" * 60)

    print(
        "Duplikasi seluruh baris:",
        int(df.duplicated().sum())
    )

    if "record_id" in df.columns:
        print(
            "Duplikasi record_id:",
            int(df["record_id"].duplicated().sum())
        )

    if "text_clean" in df.columns:
        print(
            "Duplikasi text_clean:",
            int(
                df["text_clean"].dropna().duplicated().sum()
            )
        )

# audit distribusi label

def audit_labels(df):

    print("\n" + "=" * 60)
    print("D. AUDIT DISTRIBUSI LABEL")
    print("=" * 60)

    if "is_scam" not in df.columns:
        print("Kolom is_scam tidak ditemukan.")
        return

    labels = pd.to_numeric(
        df["is_scam"],
        errors="coerce"
    )

    print("\nDistribusi label:")

    print(
        labels.value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nPersentase label:")

    print(
        (labels.value_counts(normalize=True) * 100)
        .round(2)
        .to_string()
    )

    invalid = labels.notna() & ~labels.isin([0, 1])

    print(
        "\nJumlah label di luar 0 dan 1:",
        int(invalid.sum())
    )

# audit kualitas teks

def audit_text(df):

    print("\n" + "=" * 60)
    print("E. AUDIT KUALITAS TEKS")
    print("=" * 60)

    for column in ["text_raw", "text_clean"]:

        if column not in df.columns:
            print(f"\nKolom {column} tidak ditemukan.")
            continue

        text_data = df[column].fillna("").astype(str)

        empty_count = text_data.str.strip().eq("").sum()

        print(f"\nKolom: {column}")
        print("Teks kosong:", int(empty_count))
        print("Rata-rata panjang karakter:",
              round(text_data.str.len().mean(), 2))
        print("Teks terpendek:",
              int(text_data.str.len().min()))
        print("Teks terpanjang:",
              int(text_data.str.len().max()))
        
# audit data sintetis dan bahasa

def audit_metadata(df):

    print("\n" + "=" * 60)
    print("F. AUDIT METADATA")
    print("=" * 60)

    for column in ["language", "is_synthetic",
                   "scam_category", "review_status"]:

        if column in df.columns:

            print(f"\nDistribusi {column}:")

            print(
                df[column]
                .value_counts(dropna=False)
                .to_string()
            )



# audit konsistensi kategori dan label

def audit_label_consistency(df):

    print("\n" + "=" * 60)
    print("G. AUDIT KONSISTENSI KATEGORI DAN LABEL")
    print("=" * 60)

    if "scam_category" not in df.columns:
        print("Kolom scam_category tidak ditemukan.")
        return

    if "is_scam" not in df.columns:
        print("Kolom is_scam tidak ditemukan.")
        return

    cross_tab = pd.crosstab(
        df["scam_category"],
        df["is_scam"],
        margins=True
    )

    print("\nHubungan scam_category dengan is_scam:")
    print(cross_tab.to_string())

    print("\nKategori yang memiliki lebih dari satu label:")

    category_counts = (
        df.groupby("scam_category")["is_scam"]
        .nunique()
    )

    inconsistent = category_counts[category_counts > 1]

    if inconsistent.empty:
        print("Tidak ditemukan kategori dengan label campuran.")
    else:
        print(inconsistent.to_string())

# menjalankan seluruh audit

def main():

    df = load_dataset()

    if df is None:
        return

    audit_structure(df)
    audit_missing_values(df)
    audit_duplicates(df)
    audit_labels(df)
    audit_text(df)
    audit_metadata(df)
    audit_label_consistency(df)

    print("\n" + "=" * 60)
    print("AUDIT DATASET SELESAI")
    print("=" * 60)

    print("\nDataset asli tidak mengalami perubahan.")


if __name__ == "__main__":
    main()
