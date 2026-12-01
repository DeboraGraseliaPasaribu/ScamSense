
from pathlib import Path
import joblib

# menentukan lokasi model

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR / "models" / "classifier_pipeline.joblib"
)

# memuat model

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model belum ditemukan. Jalankan train_model.py dahulu."
        )

    model = joblib.load(MODEL_PATH)

    return model

# fungsi prediksi pesan

def predict_message(message):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Pesan tidak boleh kosong.")

    # Memuat model
    model = load_model()

    # Menghitung probabilitas setiap kelas
    probabilities = model.predict_proba([message])[0]

    # Menentukan posisi kelas Scam
    classes = list(model.classes_)
    scam_index = classes.index(1)

    # Mengambil probabilitas Scam
    scam_probability = float(probabilities[scam_index])

    # Threshold hasil eksperimen
    THRESHOLD = 0.30

    # Menentukan hasil klasifikasi
    prediction = (
        1 if scam_probability >= THRESHOLD else 0
    )

    # Menentukan keterangan hasil
    if prediction == 1:
        result = "SCAM"
        description = "Pesan terindikasi sebagai penipuan."
    else:
        result = "NORMAL"
        description = (
            "Tidak ditemukan indikasi Scam "
            "yang melewati threshold."
        )

    return {
        "prediction": prediction,
        "result": result,
        "description": description,
        "scam_probability": round(
            scam_probability * 100, 2
        ),
        "threshold": THRESHOLD
    }

# pengujian langsung

if __name__ == "__main__":

    print("=" * 55)
    print("PHISHGUARD - MESSAGE PREDICTION")
    print("=" * 55)

    test_messages = [
        "Selamat Anda memenangkan hadiah 100 juta. Klik link berikut untuk klaim hadiah.",
        "Besok kita jadi bertemu di kampus jam 10 pagi?",
        "Akun bank Anda akan diblokir. Kirim kode OTP sekarang."
    ]

    for index, message in enumerate(test_messages, start=1):

        result = predict_message(message)

        print(f"\nPengujian {index}")
        print("Pesan:", message)
        print("Hasil:", result["result"])
        print("Keterangan:", result["description"])
        print(
            "Probabilitas Scam:",
            f'{result["scam_probability"]}%'
        )
