import os

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".mp4"}
MAX_AUDIO_SIZE_MB = 25


def validate_audio_file(file_path: str) -> tuple[bool, str]:
    if not file_path or not os.path.exists(file_path):
        return False, "File audio tidak ditemukan."

    if os.path.getsize(file_path) == 0:
        return False, "File audio kosong (0 byte)."

    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if size_mb > MAX_AUDIO_SIZE_MB:
        return False, f"Ukuran file ({size_mb:.1f} MB) melebihi batas {MAX_AUDIO_SIZE_MB} MB."

    _, ext = os.path.splitext(file_path.lower())
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        return False, f"Format '{ext}' tidak didukung. Gunakan: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}."

    return True, "File audio valid."