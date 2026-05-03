import re


TAG_TO_TONE = {
    "warm": "[warm]",
    "gentle": "[gentle]",
    "curious": "[curious]",
    "concerned": "[concerned]",
    "grounded": "[grounded]",
    "encouraging": "[encouraging]",
    "neutral": "",
}

TAG_PATTERN = re.compile(
    r"^\[(warm|gentle|curious|concerned|pause|grounded|encouraging)\]\s*",
    re.IGNORECASE,
)

LEADING_TONE_LABEL_PATTERN = re.compile(
    r"^(warm|gentle|curious|concerned|grounded|encouraging|neutral)\s*[:,.-]\s*",
    re.IGNORECASE,
)

EMOTION_WORDS_TO_STRIP = [
    "genuinely",
    "warmly",
    "gently",
    "curiously",
    "warmth",
    "gentleness",
    "caring",
    "empathetically",
    "softly",
    "kindly",
    "tenderly",
]


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def clean_response(text: str, voice_tone: str = "warm", language: str = "en") -> str:
    if not text:
        text = _fallback_question(language)

    text = str(text).strip()

    explicit_tag = ""
    match = TAG_PATTERN.match(text)
    if match:
        explicit_tag = f"[{match.group(1).lower()}]"
        text = text[match.end() :]

    text = re.sub(r"^\s*[-*]\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+[.)]\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*+([^*]+)\*+", r"\1", text)
    text = re.sub(r"\n+", " ", text)
    text = LEADING_TONE_LABEL_PATTERN.sub("", text)

    for word in EMOTION_WORDS_TO_STRIP:
        text = re.sub(rf"\b{word}\b", "", text, flags=re.IGNORECASE)

    sentences = _split_sentences(text)
    text = " ".join(sentences[:4])
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[,\s]+", "", text)

    if not text:
        text = _fallback_question(language)

    tag = TAG_TO_TONE.get(voice_tone, "[warm]") or explicit_tag
    if explicit_tag and explicit_tag != "[pause]":
        tag = explicit_tag
    return f"{tag} {text}".strip() if tag else text


def enforce_spoken_contract(
    text: str,
    language: str,
    mct_move: str,
    risk_level: str,
) -> str:
    if risk_level == "crisis" or mct_move in {"safety_redirect", "reflection_summary"}:
        return text

    tag = ""
    match = TAG_PATTERN.match(text)
    if match:
        tag = f"[{match.group(1).lower()}]"
        text = text[match.end() :].strip()

    sentences = _split_sentences(text)
    question_seen = False
    kept: list[str] = []
    for sentence in sentences:
        if "?" in sentence:
            if question_seen:
                continue
            question_seen = True
        kept.append(sentence)
        if question_seen:
            break

    if not question_seen:
        kept.append(_fallback_question(language))

    final_text = " ".join(kept[:4]).strip()
    return f"{tag} {final_text}".strip() if tag else final_text


def get_display_text(text: str) -> str:
    text = TAG_PATTERN.sub("", str(text))
    return re.sub(r"\s+", " ", text).strip()


def _fallback_question(language: str) -> str:
    if language == "de":
        return "Was bemerken Sie gerade, was Ihr Denken mit diesem Gefuhl macht?"
    return "What do you notice your mind doing with that feeling right now?"
