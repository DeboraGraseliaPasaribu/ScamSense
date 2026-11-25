import os
from faster_whisper import WhisperModel

_MODEL = None


def get_stt_model(model_size: str = "base") -> WhisperModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _MODEL


def transcribe_audio(
    audio_path: str,
    analysis_id: str = "PG-0001",
    segment_id: str = "S-01",
    source_type: str = "audio",
    source_note: str = "Upload audio",
    language: str = "id",
) -> dict:
    if not audio_path or not os.path.exists(audio_path):
        return {
            "segment_id": segment_id,
            "analysis_id": analysis_id,
            "source_type": source_type,
            "text_raw": "",
            "timestamp_start": None,
            "timestamp_end": None,
            "source_note": source_note,
            "extraction_status": "failed",
            "error_message": "File audio tidak ditemukan.",
        }

    try:
        model = get_stt_model()
        segments, _ = model.transcribe(audio_path, language=language)

        seg_list = list(segments)
        if not seg_list:
            return {
                "segment_id": segment_id,
                "analysis_id": analysis_id,
                "source_type": source_type,
                "text_raw": "",
                "timestamp_start": None,
                "timestamp_end": None,
                "source_note": source_note,
                "extraction_status": "failed",
                "error_message": "Tidak ada ucapan yang terdeteksi pada audio.",
            }

        full_text = " ".join(seg.text.strip() for seg in seg_list if seg.text.strip()).strip()
        start_time = seg_list[0].start
        end_time = seg_list[-1].end

        if not full_text:
            return {
                "segment_id": segment_id,
                "analysis_id": analysis_id,
                "source_type": source_type,
                "text_raw": "",
                "timestamp_start": start_time,
                "timestamp_end": end_time,
                "source_note": source_note,
                "extraction_status": "partial",
                "error_message": "Audio terdeteksi, tetapi teks hasil transkripsi kosong/tidak jelas.",
            }

        return {
            "segment_id": segment_id,
            "analysis_id": analysis_id,
            "source_type": source_type,
            "text_raw": full_text,
            "timestamp_start": round(start_time, 2),
            "timestamp_end": round(end_time, 2),
            "source_note": source_note,
            "extraction_status": "success",
            "error_message": None,
        }

    except Exception as e:
        return {
            "segment_id": segment_id,
            "analysis_id": analysis_id,
            "source_type": source_type,
            "text_raw": "",
            "timestamp_start": None,
            "timestamp_end": None,
            "source_note": source_note,
            "extraction_status": "failed",
            "error_message": f"Gagal memproses audio: {e}",
        }