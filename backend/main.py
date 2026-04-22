import json
import os
import urllib.parse
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.llm.engine import get_llm_response, get_display_text, summarize_dropped_history
from backend.stt.transcribe import transcribe_audio
from backend.tts.synthesize import text_to_speech
from backend.safety.input_gate import check_input
from backend.safety.output_gate import check_output
from backend.session.logger import (
    init_db, create_session, log_turn, end_session,
    get_session_turns, get_session_meta, save_session_notes,
    get_locked_language,
)

# ─── Q: Configurable session-length phase thresholds ─────────────────────────
ASSESSMENT_TURNS = int(os.getenv("ASSESSMENT_TURNS", "3"))
INTERVENTION_TURNS = int(os.getenv("INTERVENTION_TURNS", "10"))

app = FastAPI(title="MCT-LLM Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Transcript", "X-Response", "X-Language", "X-Crisis",
                    "X-Empty", "X-Recommended-Phase"],
)

# ─── In-memory session stores ─────────────────────────────────────────────────
conversation_store: dict[str, list] = {}
cas_store: dict[str, dict] = {}          # G: CAS state per session


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def config():
    """Return server-side phase thresholds so the frontend can sync."""
    return {
        "assessment_turns": ASSESSMENT_TURNS,
        "intervention_turns": INTERVENTION_TURNS,
    }


# ─── Session lifecycle ────────────────────────────────────────────────────────

@app.post("/session/start")
def start_session(
    participant_code: Optional[str] = None,
    voice: Optional[str] = "female",
    locked_language: Optional[str] = None,   # O: user-selected language lock
):
    session_id = create_session(participant_code, locked_language=locked_language)
    conversation_store[session_id] = []
    cas_store[session_id] = {
        "cas_pattern": "unknown",
        "positive_beliefs": [],
        "negative_beliefs": [],
        "techniques_introduced": [],
    }
    print(f"Session started: {session_id} | language_lock: {locked_language}")
    return {
        "session_id": session_id,
        "assessment_turns": ASSESSMENT_TURNS,
        "intervention_turns": INTERVENTION_TURNS,
    }


@app.post("/session/{session_id}/end")
def finish_session(session_id: str):
    end_session(session_id)
    conversation_store.pop(session_id, None)
    cas_store.pop(session_id, None)
    print(f"Session ended: {session_id}")
    return {"status": "ended"}


@app.post("/session/{session_id}/notes")
async def save_notes(session_id: str, notes: str = Form(...)):
    """P: Save post-session user reflection notes."""
    save_session_notes(session_id, notes)
    return {"status": "saved"}


@app.get("/session/{session_id}/export")
def export_session(session_id: str):
    turns = get_session_turns(session_id)
    return {"session_id": session_id, "turns": turns}


@app.get("/session/{session_id}/report")
def session_report(session_id: str):
    """M: Clinician-readable markdown report of the session."""
    turns = get_session_turns(session_id)
    meta = get_session_meta(session_id)

    if not turns:
        return Response(content="# No session data found", media_type="text/markdown")

    lines = [
        f"# MCT Session Report",
        f"",
        f"**Session ID:** {session_id}",
        f"**Language:** {meta.get('language', '?') if meta else '?'}",
        f"**Total turns:** {len(turns)}",
        f"**Started:** {meta.get('started_at', '') if meta else ''}",
        f"**Ended:** {meta.get('ended_at', '') if meta else ''}",
        f"**Crisis flag:** {'YES' if meta and meta.get('had_crisis') else 'No'}",
        f"",
    ]

    if meta and meta.get("notes_text"):
        lines += [
            "## User Reflection Notes",
            "",
            meta["notes_text"],
            "",
        ]

    # CAS pattern timeline
    phases_seen = {}
    for t in turns:
        ph = t.get("phase", "assessment")
        if ph not in phases_seen:
            phases_seen[ph] = t["turn_number"]

    lines += ["## Session Phase Timeline", ""]
    for ph, turn_num in sorted(phases_seen.items(), key=lambda x: x[1]):
        lines.append(f"- **{ph.capitalize()}** from turn {turn_num}")
    lines.append("")

    # RAG chunks per turn
    lines += ["## RAG Chunks Retrieved", ""]
    for t in turns:
        if t.get("rag_chunks_used"):
            lines.append(f"- Turn {t['turn_number']}: {t['rag_chunks_used']}")
    lines.append("")

    # Full dialogue
    lines += ["## Full Dialogue", ""]
    for t in turns:
        crisis_marker = " ⚠️ CRISIS" if t.get("is_crisis") else ""
        lines.append(f"**Turn {t['turn_number']}** | Phase: {t.get('phase', '?')} | Lang: {t.get('language', '?')}{crisis_marker}")
        lines.append(f"> **User:** {t['user_transcript']}")
        lines.append(f"> **Assistant:** {t['assistant_response']}")
        lines.append("")

    report_md = "\n".join(lines)
    return Response(content=report_md, media_type="text/markdown")


# ─── Voice turn ───────────────────────────────────────────────────────────────

@app.post("/voice-turn")
async def voice_turn(
    audio: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    turn_number: Optional[int] = Form(0),
    phase: Optional[str] = Form("assessment"),
):
    # Step 1: transcribe — O: use language lock if set
    audio_bytes = await audio.read()
    locked_lang = get_locked_language(session_id) if session_id else None
    result = transcribe_audio(audio_bytes, language=locked_lang)
    transcript = result["text"]
    language = result["language"]

    if not transcript.strip():
        return Response(
            content=b"",
            media_type="audio/wav",
            headers={
                "X-Transcript": "",
                "X-Response": "",
                "X-Language": language,
                "X-Crisis": "false",
                "X-Empty": "true",
                "X-Recommended-Phase": phase,
            }
        )

    # Step 2: input safety gate
    safety_check = check_input(transcript, language)
    if not safety_check["safe"]:
        print(f"CRISIS DETECTED [{language}]: {transcript}")
        if session_id:
            log_turn(
                session_id, turn_number, transcript,
                safety_check["message"], language, phase,
                is_crisis=True, rag_chunks=[]
            )
        crisis_audio = text_to_speech(safety_check["message"], language=language)
        return Response(
            content=crisis_audio,
            media_type="audio/wav",
            headers={
                "X-Transcript": urllib.parse.quote(transcript),
                "X-Response": urllib.parse.quote(safety_check["message"]),
                "X-Language": language,
                "X-Crisis": "true",
                "X-Empty": "false",
                "X-Recommended-Phase": phase,
            }
        )

    # Step 3: conversation history + B (session summary before trimming)
    history = conversation_store.get(session_id, []) if session_id else []
    history.append({"role": "user", "content": transcript})

    # B: Before trimming, generate a summary of dropped turns and prepend it
    WINDOW = 10
    if len(history) > WINDOW:
        to_drop = history[:-WINDOW]
        summary_text = summarize_dropped_history(to_drop, language)
        history = history[-WINDOW:]
        if summary_text:
            memory_msg = {
                "role": "system",
                "content": f"[EARLIER SESSION MEMORY] {summary_text}"
            }
            history = [memory_msg] + history

    # Step 4: LLM — G: pass CAS state, get back recommended phase
    cas_state = cas_store.get(session_id, None)
    response_text, rag_chunks, recommended_phase, updated_cas = get_llm_response(
        history, language, phase=phase, cas_state=cas_state
    )

    if session_id:
        cas_store[session_id] = updated_cas

    # Step 5: output safety gate
    output_check = check_output(response_text)
    final_response = output_check["text"]

    # Step 6: strip tags for display
    display_response = get_display_text(final_response)

    # Step 7: update history with assistant reply
    history.append({"role": "assistant", "content": display_response})
    if session_id:
        conversation_store[session_id] = history

    # Step 8: log
    if session_id:
        log_turn(
            session_id, turn_number, transcript,
            display_response, language, recommended_phase,
            rag_chunks=rag_chunks
        )

    # Step 9: TTS
    audio_response = text_to_speech(final_response, language=language)

    return Response(
        content=audio_response,
        media_type="audio/wav",
        headers={
            "X-Transcript": urllib.parse.quote(transcript),
            "X-Response": urllib.parse.quote(display_response),
            "X-Language": language,
            "X-Crisis": "false",
            "X-Empty": "false",
            "X-Recommended-Phase": recommended_phase,
        }
    )


# ─── WebSocket text interface ─────────────────────────────────────────────────

@app.websocket("/ws/chat")
async def chat_websocket(websocket: WebSocket):
    await websocket.accept()
    conversation_history: list = []
    current_language = "en"
    current_phase = "assessment"
    cas_state = {
        "cas_pattern": "unknown",
        "positive_beliefs": [],
        "negative_beliefs": [],
        "techniques_introduced": [],
    }
    print("WS client connected")
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            user_message = payload.get("message", "")
            current_language = payload.get("language", current_language)
            current_phase = payload.get("phase", current_phase)

            safety_check = check_input(user_message, current_language)
            if not safety_check["safe"]:
                await websocket.send_text(json.dumps({
                    "type": "crisis",
                    "message": safety_check["message"],
                    "language": current_language
                }))
                continue

            conversation_history.append({"role": "user", "content": user_message})

            # B: summarise dropped history for WS too
            WINDOW = 10
            if len(conversation_history) > WINDOW:
                to_drop = conversation_history[:-WINDOW]
                summary_text = summarize_dropped_history(to_drop, current_language)
                conversation_history = conversation_history[-WINDOW:]
                if summary_text:
                    conversation_history = [
                        {"role": "system", "content": f"[EARLIER SESSION MEMORY] {summary_text}"}
                    ] + conversation_history

            response_text, rag_chunks, recommended_phase, cas_state = get_llm_response(
                conversation_history, current_language, phase=current_phase, cas_state=cas_state
            )
            output_check = check_output(response_text)
            final_response = output_check["text"]
            display_response = get_display_text(final_response)
            conversation_history.append({"role": "assistant", "content": display_response})
            current_phase = recommended_phase

            await websocket.send_text(json.dumps({
                "type": "response",
                "message": display_response,
                "language": current_language,
                "recommended_phase": recommended_phase,
            }))
    except WebSocketDisconnect:
        print("WS client disconnected")
