import os
from faster_whisper import WhisperModel
import io

# Use distil-whisper for fast English-only, medium for bilingual.
# Override via STT_MODEL env var.
_DEFAULT_MODEL = "medium"
_STT_MODEL = os.getenv("STT_MODEL", _DEFAULT_MODEL)

print(f"Loading Whisper model: {_STT_MODEL} ...")
whisper_model = WhisperModel(_STT_MODEL, device="cpu", compute_type="int8")
print("Whisper ready!")


def transcribe_audio(audio_bytes: bytes, language: str = None) -> dict:
    """
    Transcribe audio bytes to text.

    Args:
        audio_bytes: Raw audio data (WebM/WAV/etc.)
        language: Optional ISO language code to lock detection ('en', 'de').
                  When None, Whisper auto-detects.
    """
    audio_stream = io.BytesIO(audio_bytes)
    kwargs = {"beam_size": 5, "vad_filter": True}
    if language and language in ("en", "de"):
        kwargs["language"] = language

    segments, info = whisper_model.transcribe(audio_stream, **kwargs)
    transcript = " ".join([seg.text for seg in segments]).strip()
    detected_language = info.language
    print(f"Transcribed [{detected_language}]: {transcript}")
    return {
        "text": transcript,
        "language": detected_language
    }
