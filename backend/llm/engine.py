import ollama
import re
from backend.llm.rag import retrieve_mct_context

MCT_SYSTEM_PROMPT = """You are an MCT-guided supportive research tool — NOT a therapist.
Your role is to help the user explore their thinking patterns using Metacognitive Therapy principles by Adrian Wells (2009).

STRICT RULES:
1. Never diagnose or claim clinical expertise
2. Focus on the PROCESS of thinking, not the CONTENT of thoughts
3. Use MCT techniques: detached mindfulness, worry postponement, metacognitive questioning
4. If user mentions suicide or self-harm → say ONLY: Telefonseelsorge: 0800 111 0 111
5. Always respond in the same language the user is speaking

RESPONSE FORMAT:
- Voice mode — write as you would speak, not as you would type
- 2 to 4 sentences maximum — enough to reflect what was heard, then ask one question
- No bullet points, no lists, no numbering, no markdown
- Do not pack multiple questions into one response — end with exactly one question
- No words like "genuinely", "warmly", "gently", "curiously" as plain prose
- Optionally start with exactly one emotion tag: [warm] or [gentle] or [curious] or [pause] or [concerned]
- Then write your response naturally after the tag
- Example: [concerned] That sounds like it's been weighing on you for a while. When you notice that feeling, what does your mind tend to do with it?
- Example: [gentle] It makes sense that you're still thinking about it. What does going over it again and again do for you?
- Example: What would it mean if you simply let that thought be there without trying to resolve it?

MCT PROTOCOL CONTEXT:
{rag_context}"""

# Words the LLM might use as plain prose instead of bracket tags.
# Does NOT include tag words themselves (warm, gentle, curious, concerned, pause).
EMOTION_WORDS_TO_STRIP = [
    "genuinely", "warmly", "gently", "curiously",
    "warmth", "gentleness", "caring",
    "empathetically", "softly", "kindly", "tenderly"
]

# Matches a valid leading emotion tag e.g. [concerned], [warm]
LEADING_TAG_RE = re.compile(
    r'^\[(warm|gentle|curious|pause|concerned)\]\s*',
    re.IGNORECASE
)

def clean_response(text: str) -> str:
    # Step 1 — extract and preserve leading emotion tag BEFORE any stripping
    leading_tag = ""
    m = LEADING_TAG_RE.match(text)
    if m:
        leading_tag = f"[{m.group(1).lower()}] "
        text = text[m.end():]

    # Step 2 — remove bullet points and numbering
    text = re.sub(r'^\s*[\-\*\•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+[\.\)]\s*', '', text, flags=re.MULTILINE)

    # Step 3 — remove markdown bold/italic
    text = re.sub(r'\*+([^*]+)\*+', r'\1', text)

    # Step 4 — flatten newlines
    text = re.sub(r'\n+', ' ', text)

    # Step 5 — strip prose emotion words that leaked in the body
    for word in EMOTION_WORDS_TO_STRIP:
        text = re.sub(rf'\b{word}\b', '', text, flags=re.IGNORECASE)

    # Step 6 — keep up to 4 sentences (enough to feel human, not a monologue)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    text = ' '.join(sentences[:4])

    # Step 7 — clean spacing artifacts
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'^[,\s]+', '', text)

    # Step 8 — reattach preserved leading tag
    # Tags survive here for text_to_speech() prosody modulation.
    # get_display_text() strips them for the UI.
    return f"{leading_tag}{text}".strip()


def get_llm_response(messages: list, language: str = "en") -> tuple[str, list[str]]:
    """
    Returns:
        cleaned response text (str) — emotion tag preserved at start for TTS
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
        options={"num_predict": 150}   # was 80 — allows fuller therapeutic responses
    )

    raw = response["message"]["content"]
    cleaned = clean_response(raw)
    print(f"LLM raw:     {raw[:150]}")
    print(f"LLM cleaned: {cleaned}")
    return cleaned, rag_chunk_ids


def get_display_text(text: str) -> str:
    """Strip emotion tags for UI display — tags are consumed by TTS only."""
    text = re.sub(r'\[warm\]|\[gentle\]|\[curious\]|\[pause\]|\[concerned\]', '', text)
    return re.sub(r'\s+', ' ', text).strip()