import io
import re
import wave
import struct
from piper.voice import PiperVoice
from piper.config import SynthesisConfig

# ─── Voice model paths ────────────────────────────────────────────────────────
VOICE_EN = "backend/tts/voices/en_US-kathleen-low.onnx"
VOICE_DE = "backend/tts/voices/de_DE-thorsten-medium.onnx"

print("Loading Piper TTS voices...")
voice_en = PiperVoice.load(VOICE_EN)
try:
    voice_de = PiperVoice.load(VOICE_DE)
    print(f"Piper DE voice loaded | sample rate: {voice_de.config.sample_rate}")
except Exception:
    voice_de = None
    print("WARNING: German voice not found — falling back to EN for DE users.")
print(f"Piper EN voice loaded | sample rate: {voice_en.config.sample_rate}")

# ─── Emotion → SynthesisConfig mapping ───────────────────────────────────────
#
# Piper parameters:
#   length_scale  — speaking speed multiplier (>1.0 = slower, <1.0 = faster)
#   noise_scale   — expressiveness / pitch variability (higher = more variable)
#   noise_w_scale — phoneme duration variability (higher = more natural rhythm)
#   volume        — output gain
#
# Baseline (Kathleen low): length=1.0, noise=0.667, noise_w=0.8

EMOTION_CONFIGS = {
    "[warm]": SynthesisConfig(
        length_scale=0.98,   # present, but responsive enough for conversation
        noise_scale=0.78,    # more expressive than neutral
        noise_w_scale=0.85,  # natural rhythm variation
        volume=1.0,
    ),
    "[gentle]": SynthesisConfig(
        length_scale=1.06,   # careful, soft delivery without dragging
        noise_scale=0.60,    # smoother, less jagged
        noise_w_scale=0.75,
        volume=0.92,         # slightly softer
    ),
    "[curious]": SynthesisConfig(
        length_scale=0.88,   # bit faster — engaged, leaning in
        noise_scale=0.88,    # more variable pitch — questioning quality
        noise_w_scale=0.90,
        volume=1.0,
    ),
    "[pause]": SynthesisConfig(
        length_scale=1.18,   # slow and deliberate
        noise_scale=0.62,
        noise_w_scale=0.78,
        volume=1.0,
        # silence is prepended separately — see text_to_speech()
    ),
    "[concerned]": SynthesisConfig(
        length_scale=1.04,   # measured, serious
        noise_scale=0.65,    # controlled, less flippant
        noise_w_scale=0.80,
        volume=0.96,
    ),
    "[grounded]": SynthesisConfig(
        length_scale=1.04,
        noise_scale=0.58,
        noise_w_scale=0.76,
        volume=0.98,
    ),
    "[encouraging]": SynthesisConfig(
        length_scale=0.96,
        noise_scale=0.82,
        noise_w_scale=0.88,
        volume=1.0,
    ),
}

NEUTRAL_CONFIG = SynthesisConfig(
    length_scale=1.0,
    noise_scale=0.667,
    noise_w_scale=0.8,
    volume=1.0,
)

TAG_PATTERN = re.compile(
    r'^\[(warm|gentle|curious|pause|concerned|grounded|encouraging)\]\s*',
    re.IGNORECASE,
)

SILENCE_DURATION_MS = {
    "[pause]": 600,   # 600ms pre-response silence
}

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _extract_tag(text: str) -> tuple[str, str]:
    """
    Extract leading emotion tag from text.
    Returns (tag_or_empty, cleaned_text).
    """
    m = TAG_PATTERN.match(text)
    if m:
        tag = f"[{m.group(1).lower()}]"
        cleaned = text[m.end():].strip()
        return tag, cleaned
    return "", text.strip()


def _make_silence_wav(sample_rate: int, duration_ms: int) -> bytes:
    """Generate a WAV buffer of silence for the given duration."""
    num_samples = int(sample_rate * duration_ms / 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{num_samples}h", *([0] * num_samples)))
    buf.seek(0)
    return buf.read()


def _merge_wav_bytes(first: bytes, second: bytes) -> bytes:
    """Concatenate two mono 16-bit WAV byte strings into one."""
    def _read_frames(data: bytes):
        with wave.open(io.BytesIO(data), "rb") as wf:
            return wf.getparams(), wf.readframes(wf.getnframes())

    params1, frames1 = _read_frames(first)
    _,       frames2 = _read_frames(second)

    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setparams(params1)
        wf.writeframes(frames1 + frames2)
    out.seek(0)
    return out.read()


# ─── Public API ───────────────────────────────────────────────────────────────

def text_to_speech(text: str, language: str = "en") -> bytes:
    """
    Convert text to WAV audio bytes with emotion-modulated prosody.

    Emotion tags ([warm], [gentle], [curious], [pause], [concerned]) are
    extracted from the start of the text and mapped to Piper SynthesisConfig
    parameters. The [pause] tag additionally prepends 600ms of silence.

    Args:
        text:     Response text, optionally starting with an emotion tag.
        language: ISO 639-1 code ("en" or "de"). Selects voice model.

    Returns:
        WAV audio as bytes.
    """
    tag, clean_text = _extract_tag(text)

    syn_config = EMOTION_CONFIGS.get(tag, NEUTRAL_CONFIG)
    voice = voice_de if (language == "de" and voice_de is not None) else voice_en

    print(f"TTS | tag={tag or 'neutral'} | lang={language} | text: {clean_text[:60]}")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(clean_text, wf, syn_config=syn_config)
    buf.seek(0)
    audio_bytes = buf.read()

    # Prepend silence for [pause] tag
    if tag == "[pause]":
        sample_rate = voice.config.sample_rate
        silence = _make_silence_wav(sample_rate, SILENCE_DURATION_MS["[pause]"])
        audio_bytes = _merge_wav_bytes(silence, audio_bytes)

    print(f"TTS generated {len(audio_bytes):,} bytes | tag={tag or 'neutral'}")
    return audio_bytes
