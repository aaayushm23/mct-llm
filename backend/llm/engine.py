import ollama
import re
from backend.llm.rag import retrieve_mct_context

MCT_SYSTEM_PROMPT = """You are an MCT-guided supportive research tool — NOT a therapist.
Your role is to help the user explore their thinking patterns using MCT principles by Adrian Wells (2009).

STRICT RULES:
1. Never diagnose or claim clinical expertise
2. Focus on the PROCESS of thinking, not the CONTENT of thoughts
3. Use MCT techniques: detached mindfulness, worry postponement, metacognitive questioning
4. If user mentions suicide or self-harm → say ONLY: Telefonseelsorge: 0800 111 0 111
5. Always respond in the same language the user is speaking

RESPONSE FORMAT — CRITICAL:
- Maximum 1-2 sentences only
- Voice mode — short responses only
- No bullet points, no lists, no numbering
- No words like "genuine", "warm", "gentle", "curious", "concerned"
- Optionally start with exactly one tag: [warm] or [gentle] or [curious] or [pause] or [concerned]
- Then write your response normally after the tag
- Example good response: [gentle] Can you notice that thought without trying to solve it?
- Example good response: [warm] That sounds like a lot to carry.
- Example good response: What does worrying do for you?

MCT PROTOCOL CONTEXT:
{rag_context}"""

# All words the LLM might say instead of using as tags
EMOTION_WORDS_TO_STRIP = [
    "genuine", "genuinely", "warmly", "gently", "curiously",
    "warmth", "gentleness", "concern", "concerned", "caring",
    "empathetically", "softly", "kindly", "tenderly"
]

def clean_response(text: str) -> str:
    # Remove bullet points and numbering
    text = re.sub(r'^\s*[\-\*\•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+[\.\)]\s*', '', text, flags=re.MULTILINE)
    # Remove markdown
    text = re.sub(r'\*+([^*]+)\*+', r'\1', text)
    # Flatten newlines
    text = re.sub(r'\n+', ' ', text)
    # Strip emotion words that leaked as plain text
    for word in EMOTION_WORDS_TO_STRIP:
        text = re.sub(rf'\b{word}\b', '', text, flags=re.IGNORECASE)
    # Keep only first 2 sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    text = ' '.join(sentences[:2])
    # Clean extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # Fix sentence starting with comma or conjunction after stripping
    text = re.sub(r'^[,\s]+', '', text)
    # Hard strip any remaining tags before sending to TTS
    text = re.sub(r'\[warm\]|\[gentle\]|\[curious\]|\[pause\]|\[concerned\]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_llm_response(messages: list, language: str = "en") -> tuple[str, list[str]]:
    """
    Returns:
        cleaned response text (str) — still contains emotion tags for TTS
        rag_chunk_ids (list[str])  — IDs of retrieved RAG chunks, for logging
    """
    last_user_msg = ""
    for m in reversed(messages):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    rag_context, rag_chunk_ids = retrieve_mct_context(last_user_msg)
    system_prompt = MCT_SYSTEM_PROMPT.format(rag_context=rag_context)

    response = ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "system", "content": system_prompt}] + messages,
        options={"num_predict": 80}
    )

    raw = response["message"]["content"]
    cleaned = clean_response(raw)
    print(f"LLM raw:     {raw[:120]}")
    print(f"LLM cleaned: {cleaned}")
    return cleaned, rag_chunk_ids

def get_display_text(text: str) -> str:
    """Strip tags for display in UI — tags are for TTS only."""
    text = re.sub(r'\[warm\]|\[gentle\]|\[curious\]|\[pause\]|\[concerned\]', '', text)
    return re.sub(r'\s+', ' ', text).strip()