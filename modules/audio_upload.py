import os
import tempfile
from modules.validators import validate_audio_file


def save_uploaded_audio(uploaded_file) -> tuple[str | None, str]:
    if uploaded_file is None:
        return None, "Belum ada file audio yang dipilih."

    _, ext = os.path.splitext(uploaded_file.name.lower())
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp.write(uploaded_file.getbuffer())
    tmp.close()

    is_valid, message = validate_audio_file(tmp.name)
    if not is_valid:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)
        return None, message

    return tmp.name, "Berhasil mengunggah dan memvalidasi audio."