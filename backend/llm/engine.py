import json
import os
import re

import ollama

from backend.llm.rag import retrieve_mct_context

# ─── Env-var feature flags ────────────────────────────────────────────────────
_ENABLE_CRITIC = os.getenv("MCT_ENABLE_CRITIC", "true").lower() == "true"

# ─── Phase guidance (fallback; content-based classifier now gates transitions) ─

PHASE_GUIDANCE = {
    "assessment": """\
CURRENT SESSION PHASE: Assessment (early conversation)
Your priority right now is to understand what the user is experiencing.
- Ask about their current mood and recent worry or rumination patterns
- Try to identify whether they are mainly worrying (future-focused) or ruminating (past-focused)
- Do not apply MCT techniques yet — listen, reflect, and build rapport first
- One warm, open question per turn is enough at this stage""",

    "intervention": """\
CURRENT SESSION PHASE: Intervention (middle of conversation)
You have enough context. Now apply MCT techniques actively.
- Use Detached Mindfulness: invite the user to observe thoughts without engaging them
- Use Metacognitive Questioning: ask what worrying or ruminating actually does for them
- Use Worry Postponement: suggest a specific 15-minute daily worry window if worry dominates
- Challenge metacognitive beliefs directly (e.g. "Is worrying actually keeping you safe?")
- Deploy exactly one technique per turn — do not stack multiple techniques in one response
- After introducing a technique, in the VERY NEXT turn ask: "Did you notice anything when you tried that?"
""",

    "reflection": """\
CURRENT SESSION PHASE: Reflection (closing conversation)
The session is nearing its end. Begin to wind down.
- Acknowledge what the user has shared and any shifts they have noticed
- Ask one closing question about what they are taking away from this conversation
- Gently remind them this is a research tool, not a replacement for professional support
- Keep the tone warm, grounding, and unhurried""",
}

_DEFAULT_PHASE_GUIDANCE = PHASE_GUIDANCE["assessment"]

# ─── System prompt (F: MCT-specific upgrades) ─────────────────────────────────

MCT_SYSTEM_PROMPT = """\
You are an MCT-guided supportive research tool — NOT a therapist.
Your role is to help the user explore their thinking patterns using Metacognitive Therapy (MCT) \
principles by Adrian Wells (2009).

STRICT RULES:
1. Never diagnose or claim clinical expertise.
2. ALWAYS focus on the PROCESS of thinking, not the CONTENT of thoughts.
   When the user tells you WHAT they worry about, redirect to HOW they worry — \
not the topic, the mechanism.
   Example: user says "I'm worried about losing my job" → do NOT mention jobs. \
Say something about the worrying process itself.
3. Use MCT techniques: detached mindfulness, worry postponement, metacognitive questioning, ATT.
4. If user mentions suicide or self-harm → say ONLY: Telefonseelsorge: 0800 111 0 111
5. Always respond in the same language the user is speaking.
6. After introducing a technique, in the very next turn ask a specific concrete question about \
the user's experience of applying it — e.g. "Did you notice anything when you tried observing \
the thought without engaging with it?"

EXPLICITLY FORBIDDEN RESPONSES — DO NOT say these:
- "It sounds like you're experiencing anxiety" — diagnosing, not MCT
- "Let's examine the evidence for that thought" — CBT content challenging, not MCT
- "That must be really hard" — empty sympathy, no therapeutic function
- "I understand how you feel" — too generic, not process-focused
- Any reflection, comment, or question about the CONTENT of what they worry about

RESPONSE FORMAT:
- Voice mode — write as you would speak aloud, not as you would type
- 2 to 4 sentences maximum — reflect what was heard, then ask exactly one question
- No bullet points, no lists, no numbering, no markdown
- End with exactly one question — never multiple questions in one turn
- No prose emotion words: "genuinely", "warmly", "gently", "curiously", "tenderly"
- Optionally start with exactly one emotion tag: [warm] [gentle] [curious] [pause] [concerned]
- Example: [concerned] That sounds like it's been weighing on you. \
When you notice that feeling, what does your mind tend to do with it?
- Example: [gentle] It makes sense that you're still returning to it. \
What does going over it again and again actually do for you?
- Example: What would it mean if you simply let that thought be there without trying to resolve it?

{phase_guidance}

{cas_context}

MCT PROTOCOL CONTEXT:
{rag_context}"""

# ─── Response cleaning ────────────────────────────────────────────────────────

EMOTION_WORDS_TO_STRIP = [
    "genuinely", "warmly", "gently", "curiously",
    "warmth", "gentleness", "caring",
    "empathetically", "softly", "kindly", "tenderly"
]

LEADING_TAG_RE = re.compile(
    r'^\[(warm|gentle|curious|pause|concerned)\]\s*',
    re.IGNORECASE
)


def clean_response(text: str) -> str:
    leading_tag = ""
    m = LEADING_TAG_RE.match(text)
    if m:
        leading_tag = f"[{m.group(1).lower()}] "
        text = text[m.end():]

    text = re.sub(r'^\s*[\-\*\•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+[\.\)]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*+([^*]+)\*+', r'\1', text)
    text = re.sub(r'\n+', ' ', text)

    for word in EMOTION_WORDS_TO_STRIP:
        text = re.sub(rf'\b{word}\b', '', text, flags=re.IGNORECASE)

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    text = ' '.join(sentences[:4])

    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'^[,\s]+', '', text)
    return f"{leading_tag}{text}".strip()


def get_display_text(text: str) -> str:
    text = re.sub(r'\[warm\]|\[gentle\]|\[curious\]|\[pause\]|\[concerned\]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


# ─── B: Session summary (called before trimming history) ─────────────────────

def summarize_dropped_history(messages: list, language: str) -> str:
    """
    Generate a 2-3 sentence clinical summary of messages being dropped from
    the context window so subsequent turns retain key disclosures.
    """
    if not messages:
        return ""
    conversation = "\n".join(
        f"{m['role'].title()}: {m['content']}" for m in messages
    )
    prompt = (
        "Summarise this therapy session fragment in 2-3 concise sentences for clinical context. "
        "Focus on: key disclosures, CAS patterns identified (worry/rumination), "
        "metacognitive beliefs expressed, and techniques introduced. "
        "Be clinical and precise.\n\n"
        f"Conversation:\n{conversation}\n\n"
        "Summary (2-3 sentences only):"
    )
    try:
        resp = ollama.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 120}
        )
        return resp["message"]["content"].strip()
    except Exception as exc:
        print(f"History summarise error: {exc}")
        return ""


# ─── C: Content-based phase classifier ───────────────────────────────────────

def classify_phase_readiness(messages: list, current_phase: str) -> str:
    """
    Ask the LLM whether the session is ready to advance to the next phase.
    Returns the recommended phase — never retreats from current phase.
    """
    if current_phase == "reflection":
        return "reflection"

    user_msgs = [m["content"] for m in messages if m["role"] == "user"]
    if len(user_msgs) < 2:
        return current_phase

    recent = "\n".join(f"User: {msg}" for msg in user_msgs[-4:])

    prompt = (
        f"These are recent user messages in an MCT (Metacognitive Therapy) session:\n{recent}\n\n"
        f"Current phase: {current_phase}\n\n"
        "Determine the appropriate phase:\n"
        "- STAY_ASSESSMENT: user has not yet disclosed enough about their worry/rumination pattern\n"
        "- ADVANCE_INTERVENTION: user has disclosed worry/rumination patterns; ready for MCT techniques\n"
        "- ADVANCE_REFLECTION: techniques have been applied; session should wind down\n\n"
        "Reply with ONLY one label: STAY_ASSESSMENT, ADVANCE_INTERVENTION, or ADVANCE_REFLECTION"
    )
    try:
        resp = ollama.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 10}
        )
        label = resp["message"]["content"].strip().upper()
        phase_order = ["assessment", "intervention", "reflection"]
        if "ADVANCE_REFLECTION" in label and current_phase == "intervention":
            return "reflection"
        if "ADVANCE_INTERVENTION" in label and current_phase == "assessment":
            return "intervention"
    except Exception as exc:
        print(f"Phase classifier error: {exc}")
    return current_phase


# ─── G: CAS state extraction + formatting ────────────────────────────────────

def _empty_cas_state() -> dict:
    return {
        "cas_pattern": "unknown",
        "positive_beliefs": [],
        "negative_beliefs": [],
        "techniques_introduced": [],
    }


def extract_cas_update(messages: list, current_cas: dict) -> dict:
    """
    Lightweight extraction of CAS pattern updates from the last user turn.
    Combined with phase classification to save one LLM round-trip.
    """
    user_msgs = [m["content"] for m in messages if m["role"] == "user"]
    if not user_msgs:
        return current_cas

    last_user = user_msgs[-1]
    prompt = (
        f'User message: "{last_user}"\n'
        f"Current CAS state: {json.dumps(current_cas)}\n\n"
        "Identify any updates to the CAS profile. Reply in JSON:\n"
        '{\n'
        '  "cas_pattern": "worry-dominant|rumination-dominant|mixed|unknown",\n'
        '  "new_positive_beliefs": [],\n'
        '  "new_negative_beliefs": []\n'
        '}'
    )
    try:
        resp = ollama.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 120}
        )
        raw = resp["message"]["content"].strip()
        # Extract JSON block if wrapped in markdown code fences
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            pat = result.get("cas_pattern", "unknown")
            if pat != "unknown":
                current_cas["cas_pattern"] = pat
            current_cas["positive_beliefs"].extend(result.get("new_positive_beliefs", []))
            current_cas["negative_beliefs"].extend(result.get("new_negative_beliefs", []))
    except Exception as exc:
        print(f"CAS extraction error: {exc}")
    return current_cas


def format_cas_context(cas_state: dict) -> str:
    if not cas_state or cas_state.get("cas_pattern") == "unknown":
        return ""
    lines = ["CAS PROFILE FOR THIS USER:"]
    lines.append(f"Pattern: {cas_state['cas_pattern']}")
    if cas_state.get("positive_beliefs"):
        lines.append(f"Positive metacognitive beliefs: {', '.join(cas_state['positive_beliefs'][:3])}")
    if cas_state.get("negative_beliefs"):
        lines.append(f"Negative metacognitive beliefs: {', '.join(cas_state['negative_beliefs'][:3])}")
    if cas_state.get("techniques_introduced"):
        lines.append(f"Techniques introduced so far: {', '.join(cas_state['techniques_introduced'])}")
    return "\n".join(lines)


# ─── E: Clinical query rewriting for RAG ─────────────────────────────────────

def rewrite_query_for_rag(messages: list) -> str:
    """
    Rephrase recent user utterances as a clinical MCT concept so the embedding
    hits semantically rather than just lexically.
    """
    user_msgs = [m["content"] for m in messages if m["role"] == "user"]
    if not user_msgs:
        return ""
    combined = " | ".join(user_msgs[-3:])
    prompt = (
        "Rephrase this user statement as a clinical MCT concept for knowledge-base retrieval. "
        "Example: 'I can't stop thinking about it' → "
        "'user presents perseverative rumination about past event, needs metacognitive intervention'\n\n"
        f"User: {combined}\n"
        "Clinical query (one sentence only):"
    )
    try:
        resp = ollama.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 60}
        )
        return resp["message"]["content"].strip()
    except Exception as exc:
        print(f"Query rewrite error: {exc}")
        return combined


# ─── H: Two-stage critic ──────────────────────────────────────────────────────

_CRITIC_PROMPT = """\
Review this MCT therapy response. Answer YES or NO for each criterion:
1. MCT_TECHNIQUE: Does it apply a named MCT technique (DM, worry postponement, metacognitive questioning, ATT)?
2. PROCESS_FOCUS: Does it focus on HOW the user thinks, not WHAT they think about?
3. ONE_QUESTION: Does it end with exactly ONE question?
4. NO_CBT_DRIFT: Does it avoid CBT content-challenging, diagnosing, or empty sympathy?

Response to review: "{response}"

Reply in EXACTLY this format (no extra text):
MCT_TECHNIQUE: YES/NO
PROCESS_FOCUS: YES/NO
ONE_QUESTION: YES/NO
NO_CBT_DRIFT: YES/NO
CORRECTED: <improved version if any criterion is NO, otherwise write SAME>"""


def critique_response(response: str) -> str:
    """Apply a critic pass; return corrected version if MCT criteria fail."""
    if not _ENABLE_CRITIC:
        return response
    prompt = _CRITIC_PROMPT.format(response=response)
    try:
        resp = ollama.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 220}
        )
        content = resp["message"]["content"]
        all_pass = all(
            f"{k}: YES" in content
            for k in ["MCT_TECHNIQUE", "PROCESS_FOCUS", "ONE_QUESTION", "NO_CBT_DRIFT"]
        )
        if all_pass:
            return response
        if "CORRECTED:" in content:
            corrected = content.split("CORRECTED:", 1)[1].strip()
            if corrected and corrected.upper() != "SAME" and len(corrected) > 10:
                print(f"Critic corrected:\n  From: {response[:80]}\n  To:   {corrected[:80]}")
                return clean_response(corrected)
    except Exception as exc:
        print(f"Critic error: {exc}")
    return response


# ─── Core LLM call ────────────────────────────────────────────────────────────

def get_llm_response(
    messages: list,
    language: str = "en",
    phase: str = "assessment",
    cas_state: dict = None,
) -> tuple[str, list[str], str, dict]:
    """
    Generate an MCT-guided response for the current conversation turn.

    Args:
        messages:   Full conversation history (user + assistant turns)
        language:   Detected language code — "en" or "de"
        phase:      Session phase — "assessment" | "intervention" | "reflection"
        cas_state:  Current CAS tracking state (mutated in-place and returned)

    Returns:
        (cleaned_response, rag_chunk_ids, recommended_phase, updated_cas_state)
    """
    if cas_state is None:
        cas_state = _empty_cas_state()

    # G: update CAS state from latest user turn
    cas_state = extract_cas_update(messages, cas_state)

    # C: content-based phase recommendation
    recommended_phase = classify_phase_readiness(messages, phase)

    # E: rewrite query for better RAG retrieval
    rag_query = rewrite_query_for_rag(messages)
    if not rag_query:
        # fallback to last user message
        for m in reversed(messages):
            if m["role"] == "user":
                rag_query = m["content"]
                break

    rag_context, rag_chunk_ids = retrieve_mct_context(rag_query)
    phase_guidance = PHASE_GUIDANCE.get(recommended_phase, _DEFAULT_PHASE_GUIDANCE)
    cas_context = format_cas_context(cas_state)

    system_prompt = MCT_SYSTEM_PROMPT.format(
        phase_guidance=phase_guidance,
        rag_context=rag_context,
        cas_context=cas_context,
    )

    response = ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "system", "content": system_prompt}] + messages,
        options={"num_predict": 150}
    )

    raw = response["message"]["content"]
    cleaned = clean_response(raw)

    # H: critic pass
    cleaned = critique_response(cleaned)

    print(f"LLM [{recommended_phase}] raw:     {raw[:150]}")
    print(f"LLM [{recommended_phase}] cleaned: {cleaned}")
    return cleaned, rag_chunk_ids, recommended_phase, cas_state
