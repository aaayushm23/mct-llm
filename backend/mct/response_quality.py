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

QUESTION_REQUIRED_MOVES = {
    "assessment_opening",
    "cas_mapping",
    "metacognitive_belief_exploration",
    "technique_followup",
}

NO_QUESTION_MOVES = {
    "process_reflection",
    "detached_mindfulness",
    "worry_postponement",
    "attention_training",
    "situational_attention_refocusing",
    "reflection_summary",
    "safety_redirect",
}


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
    text = " ".join(sentences[:3])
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
    if risk_level == "crisis" or mct_move == "safety_redirect":
        return text

    tag = ""
    match = TAG_PATTERN.match(text)
    if match:
        tag = f"[{match.group(1).lower()}]"
        text = text[match.end() :].strip()

    sentences = _split_sentences(text)
    requires_question = mct_move in QUESTION_REQUIRED_MOVES
    should_avoid_question = mct_move in NO_QUESTION_MOVES
    question_seen = False
    kept: list[str] = []

    for sentence in sentences:
        if "?" in sentence:
            if should_avoid_question:
                continue
            if question_seen:
                continue
            question_seen = True
            sentence = _simplify_question(sentence)
        kept.append(sentence)
        if requires_question and question_seen:
            break

    if requires_question and not question_seen:
        kept.append(_fallback_question(language))
    if not kept:
        kept.append(_fallback_statement(language, mct_move))

    final_text = " ".join(kept[:3]).strip()
    return f"{tag} {final_text}".strip() if tag else final_text


def get_display_text(text: str) -> str:
    text = TAG_PATTERN.sub("", str(text))
    return re.sub(r"\s+", " ", text).strip()


def _fallback_question(language: str) -> str:
    if language == "de":
        return "Was bemerken Sie gerade, was Ihr Denken mit diesem Gefuhl macht?"
    return "What do you notice your mind doing with that feeling right now?"


def _simplify_question(sentence: str) -> str:
    question_at = sentence.find("?")
    if question_at < 0:
        return sentence

    question = sentence[:question_at].strip()
    tail = sentence[question_at + 1 :].strip()
    lowered = question.lower()
    split_markers = [
        " and how ",
        " and what ",
        " and whether ",
        " and if ",
        " or whether ",
        " or if ",
    ]
    for marker in split_markers:
        marker_at = lowered.find(marker)
        if marker_at > 18:
            question = question[:marker_at].rstrip(" ,;:")
            break

    simplified = f"{question}?"
    return f"{simplified} {tail}".strip() if tail else simplified


def _fallback_statement(language: str, mct_move: str) -> str:
    if language == "de":
        if mct_move == "reflection_summary":
            return "Wir konnen hier gut pausieren und das erkannte Muster fur die nachste Sitzung festhalten."
        if mct_move == "worry_postponement":
            return "Fur diesen Moment lassen Sie die Sorge bis zu einem festgelegten Sorgefenster warten und richten die Aufmerksamkeit zuruck in den Raum."
        if mct_move == "attention_training":
            return "Lenken Sie die Aufmerksamkeit kurz auf die Gerausche um Sie herum und lassen Sie innere Signale im Hintergrund sein."
        if mct_move == "detached_mindfulness":
            return "Behandeln Sie den Gedanken fur einen Moment als mentales Ereignis und lassen Sie ihn da sein, ohne ihn weiter zu bearbeiten."
        return "Lassen Sie uns diesen Prozess festhalten und beim Muster bleiben, statt den Inhalt weiter zu prufen."

    if mct_move == "reflection_summary":
        return "We can pause here and hold on to the pattern that became visible for the next session."
    if mct_move == "worry_postponement":
        return "For now, let the worry wait until a chosen worry window and bring attention back to the room."
    if mct_move == "attention_training":
        return "Shift attention briefly to the sounds around you and let inner signals sit in the background."
    if mct_move == "detached_mindfulness":
        return "Treat the thought as a mental event for a moment and allow it to be there without working on it."
    return "Let us hold that process in view and stay with the pattern rather than checking the content."
