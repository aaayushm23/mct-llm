import io
import wave
import re
from piper.voice import PiperVoice

VOICE_MODEL_PATH = "backend/tts/voices/en_US-kathleen-low.onnx"

print("Loading Piper TTS voice...")
voice = PiperVoice.load(VOICE_MODEL_PATH)
print(f"Piper TTS ready! Sample rate: {voice.config.sample_rate}")

def add_natural_pauses(text: str) -> str:
    """Add natural pause markers between sentences for more human-like delivery."""
    # Add slight pause after punctuation
    text = re.sub(r'([.!?])\s+', r'\1  ', text)
    # Add pause after commas
    text = re.sub(r'([,;])\s+', r'\1 ', text)
    return text.strip()

def text_to_speech(text: str) -> bytes:
    """Convert text to WAV audio bytes with natural pacing."""
    processed = add_natural_pauses(text)
    
    wav_buffer = io.BytesIO()
    wav_writer = wave.open(wav_buffer, "wb")
    voice.synthesize_wav(processed, wav_writer)
    wav_writer.close()
    wav_buffer.seek(0)
    result = wav_buffer.read()
    print(f"TTS generated {len(result)} bytes of audio")
    return result