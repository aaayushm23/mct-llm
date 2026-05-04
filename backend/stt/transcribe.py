from faster_whisper import WhisperModel
import io
import re

from backend.config import settings

print("Loading Whisper model...")
whisper_model = WhisperModel(settings.stt_model, device="cpu", compute_type="int8")
print("Whisper ready!")


def _normalise_segment(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _dedupe_repeated_segments(transcript: str) -> str:
    pieces = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", transcript.strip())
        if part.strip()
    ]
    if len(pieces) <= 1:
        return transcript.strip()

    kept: list[str] = []
    normalised_kept: list[str] = []
    for piece in pieces:
        norm = _normalise_segment(piece)
        if not norm:
            continue

        is_duplicate = False
        for previous_norm in normalised_kept[-3:]:
            if norm == previous_norm:
                is_duplicate = True
                break
            if len(norm) >= 24 and norm in previous_norm:
                is_duplicate = True
                break
            if len(previous_norm) >= 24 and previous_norm in norm:
                kept.pop()
                normalised_kept.pop()
                break

        if not is_duplicate:
            kept.append(piece)
            normalised_kept.append(norm)

    return " ".join(kept).strip()

def transcribe_audio(audio_bytes: bytes) -> dict:
    audio_stream = io.BytesIO(audio_bytes)
    segments, info = whisper_model.transcribe(
        audio_stream,
        beam_size=settings.stt_beam_size,
        condition_on_previous_text=False,
        temperature=0.0,
        vad_filter=True,
    )
    transcript = " ".join([seg.text for seg in segments]).strip()
    transcript = _dedupe_repeated_segments(transcript)
    detected_language = info.language  # "de" or "en" etc.
    print(f"Transcribed [{detected_language}]: {transcript}")
    return {
        "text": transcript,
        "language": detected_language
    }
