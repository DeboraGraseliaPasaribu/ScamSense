import os
from modules.validators import validate_audio_file
from modules.speech_to_text import transcribe_audio


def run_tests():
    # 1. Uji validasi file yang tidak ada
    ok_missing, msg_missing = validate_audio_file("data/sample_inputs/tidak_ada.wav")
    print("[TEST 1 - Missing File]:", ok_missing, "|", msg_missing)

    # 2. Uji transcribe pada file yang tidak ada -> harus mengembalikan status 'failed'
    seg_failed = transcribe_audio(
        "data/sample_inputs/tidak_ada.wav",
        analysis_id="PG-TEST-01",
        segment_id="S-01",
        source_type="audio",
        source_note="Unit test missing audio",
    )
    print("[TEST 2 - Failed Segment]:", seg_failed)

    # 3. Uji file audio nyata jika tersedia di data/sample_inputs/
    sample_dir = "data/sample_inputs"
    if os.path.exists(sample_dir):
        candidates = [
            os.path.join(sample_dir, f)
            for f in os.listdir(sample_dir)
            if os.path.splitext(f.lower())[1] in {".wav", ".mp3", ".m4a", ".ogg", ".mp4"}
        ]
        if candidates:
            sample_path = candidates[0]
            ok_valid, msg_valid = validate_audio_file(sample_path)
            print("[TEST 3a - Validate Sample]:", sample_path, "->", ok_valid, "|", msg_valid)
            if ok_valid:
                seg_real = transcribe_audio(
                    sample_path,
                    analysis_id="PG-TEST-02",
                    segment_id="S-01",
                    source_type="audio",
                    source_note=f"Sample test: {os.path.basename(sample_path)}",
                )
                print("[TEST 3b - Transcribe Sample]:", seg_real)
        else:
            print("[TEST 3 - Skip]: Belum ada file .wav/.mp3/.m4a/.ogg di data/sample_inputs/")


if __name__ == "__main__":
    run_tests()