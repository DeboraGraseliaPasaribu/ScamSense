
import unittest

from modules.predict import predict_message


class TestPhishGuardPrediction(unittest.TestCase):

    # ======================================
    # 1. TEST PESAN SCAM
    # ======================================

    def test_scam_message(self):

        message = (
            "Selamat Anda memenangkan hadiah 100 juta. "
            "Klik link berikut untuk klaim hadiah."
        )

        result = predict_message(message)

        self.assertEqual(result["result"], "SCAM")
        self.assertEqual(result["prediction"], 1)

    # ======================================
    # 2. TEST PESAN NORMAL
    # ======================================

    def test_normal_message(self):

        message = (
            "Besok kita jadi bertemu di kampus jam 10 pagi?"
        )

        result = predict_message(message)

        self.assertEqual(result["result"], "NORMAL")
        self.assertEqual(result["prediction"], 0)

    # ======================================
    # 3. TEST PESAN OTP
    # ======================================

    def test_otp_message(self):

        message = (
            "Akun bank Anda akan diblokir. "
            "Kirim kode OTP sekarang."
        )

        result = predict_message(message)

        self.assertEqual(result["result"], "SCAM")
        self.assertEqual(result["prediction"], 1)

    # ======================================
    # 4. TEST PROBABILITAS
    # ======================================

    def test_probability_range(self):

        message = "Besok kita bertemu di kampus."

        result = predict_message(message)

        probability = result["scam_probability"]

        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 100)

    # ======================================
    # 5. TEST THRESHOLD
    # ======================================

    def test_threshold_value(self):

        message = "Akun Anda akan diblokir."

        result = predict_message(message)

        self.assertEqual(result["threshold"], 0.30)

    # ======================================
    # 6. TEST PESAN KOSONG
    # ======================================

    def test_empty_message(self):

        with self.assertRaises(ValueError):
            predict_message("")

    # ======================================
    # 7. TEST INPUT BUKAN TEKS
    # ======================================

    def test_invalid_input(self):

        with self.assertRaises(ValueError):
            predict_message(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
