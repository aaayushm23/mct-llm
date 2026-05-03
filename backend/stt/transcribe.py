from faster_whisper import WhisperModel
import io

from backend.config import settings

print("Loading Whisper model...")
whisper_model = WhisperModel(settings.stt_model, device="cpu", compute_type="int8")
print("Whisper ready!")

def transcribe_audio(audio_bytes: bytes) -> dict:
    audio_stream = io.BytesIO(audio_bytes)
    segments, info = whisper_model.transcribe(
        audio_stream,
        beam_size=5,
        vad_filter=True,
    )
    transcript = " ".join([seg.text for seg in segments]).strip()
    detected_language = info.language  # "de" or "en" etc.
    print(f"Transcribed [{detected_language}]: {transcript}")
    return {
        "text": transcript,
        "language": detected_language
    }
