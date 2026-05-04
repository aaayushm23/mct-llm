from typing import Any, Optional
import json
import time
import urllib.parse

from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.config import settings
from backend.llm.engine import (
    generate_mct_session_report,
    get_default_session_state,
    get_display_text,
    run_mct_brain,
)
from backend.mct.schema import normalize_analysis, update_session_state
from backend.safety.input_gate import check_input
from backend.safety.output_gate import check_output
from backend.session.logger import (
    create_session,
    end_session,
    get_saved_session_state,
    get_session_turns,
    get_turn_analysis,
    init_db,
    log_turn,
    log_turn_analysis,
    save_session_state,
)
from backend.stt.transcribe import transcribe_audio
from backend.tts.synthesize import text_to_speech


app = FastAPI(title="MCT-LLM Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


conversation_store: dict[str, list[dict[str, str]]] = {}
session_turn_count_store: dict[str, int] = {}


def determine_phase(user_turn_number: int) -> str:
    if user_turn_number > settings.intervention_turns:
        return "reflection"
    if user_turn_number > settings.assessment_turns:
        return "intervention"
    return "assessment"


def quote_header(value: str) -> str:
    return urllib.parse.quote(value or "")


def get_or_create_session_state(session_id: Optional[str]) -> dict[str, Any]:
    if not session_id:
        return get_default_session_state()

    state = get_saved_session_state(session_id)
    if state:
        return state

    state = get_default_session_state()
    save_session_state(session_id, state)
    return state


def get_conversation_history(session_id: Optional[str]) -> list[dict[str, str]]:
    if not session_id:
        return []
    if session_id in conversation_store:
        return conversation_store[session_id]

    turns = get_session_turns(session_id)[-6:]
    history: list[dict[str, str]] = []
    for turn in turns:
        user_text = turn.get("user_transcript")
        assistant_text = turn.get("assistant_response")
        if user_text:
            history.append({"role": "user", "content": user_text})
        if assistant_text:
            history.append({"role": "assistant", "content": assistant_text})

    conversation_store[session_id] = history[-12:]
    return conversation_store[session_id]


def get_backend_turn_number(
    session_id: Optional[str],
    client_turn_number: int,
) -> int:
    if not session_id:
        return client_turn_number or 1

    previous_count = session_turn_count_store.get(session_id)
    if previous_count is None:
        previous_count = len(get_session_turns(session_id))

    backend_turn_number = previous_count + 1
    session_turn_count_store[session_id] = backend_turn_number
    return backend_turn_number


def latest_language(turns: list[dict[str, Any]]) -> str:
    for turn in reversed(turns):
        language = turn.get("language")
        if language:
            return language
    return "en"


def elapsed_ms(started_at: float) -> str:
    return str(int((time.perf_counter() - started_at) * 1000))


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok", "local_only": settings.local_only}


@app.get("/config")
def get_config():
    return {
        "assessment_turns": settings.assessment_turns,
        "intervention_turns": settings.intervention_turns,
        "critic_enabled": settings.critic_enabled,
        "llm_model": settings.llm_model,
        "stt_model": settings.stt_model,
        "stt_beam_size": settings.stt_beam_size,
        "ollama_host": settings.ollama_host,
        "chroma_path": settings.chroma_path,
        "embedding_model": settings.embedding_model,
        "rag_results": settings.rag_results,
        "fast_turn_mode": settings.fast_turn_mode,
        "llm_num_ctx": settings.llm_num_ctx,
        "llm_num_predict": settings.llm_num_predict,
        "llm_fast_num_predict": settings.llm_fast_num_predict,
        "llm_context_turns": settings.llm_context_turns,
        "local_only": settings.local_only,
        "phase_owner": "backend_mct_engine",
        "brain_mode": (
            "fast_local_mct_reasoner"
            if settings.fast_turn_mode
            else "structured_mct_reasoner"
        ),
        "voice_tones": [
            "warm",
            "gentle",
            "curious",
            "concerned",
            "grounded",
            "encouraging",
        ],
        "reporting": "foundation_enabled",
    }


def build_report_payload(session_id: str) -> dict[str, Any]:
    turns = get_session_turns(session_id)
    turn_analysis = get_turn_analysis(session_id)
    session_state = get_or_create_session_state(session_id)
    language = latest_language(turns)

    report_markdown = generate_mct_session_report(
        session_id=session_id,
        turns=turns,
        session_state=session_state,
        turn_analysis=turn_analysis,
        language=language,
    )

    return {
        "session_id": session_id,
        "report_type": "mct_clinician_handoff",
        "report_markdown": report_markdown,
        "session_state": session_state,
        "turn_analysis": turn_analysis,
    }


@app.post("/session/start")
def start_session(
    participant_code: Optional[str] = None,
    voice: Optional[str] = "default",
):
    session_id = create_session(participant_code)
    initial_state = get_default_session_state()

    conversation_store[session_id] = []
    session_turn_count_store[session_id] = 0
    save_session_state(session_id, initial_state)

    print(
        f"Session started: {session_id} | "
        f"participant: {participant_code} | voice: {voice}"
    )

    return {
        "session_id": session_id,
        "phase": initial_state["phase"],
        "turn_number": 0,
        "local_only": settings.local_only,
    }


@app.post("/session/{session_id}/end")
def finish_session(session_id: str):
    end_session(session_id)
    conversation_store.pop(session_id, None)
    session_turn_count_store.pop(session_id, None)
    print(f"Session ended: {session_id}")
    return {"status": "ended"}


@app.get("/session/{session_id}/export")
def export_session(session_id: str):
    return {
        "session_id": session_id,
        "turns": get_session_turns(session_id),
        "session_state": get_or_create_session_state(session_id),
        "turn_analysis": get_turn_analysis(session_id),
    }


@app.get("/session/{session_id}/report")
def report_session(session_id: str):
    return build_report_payload(session_id)


@app.get("/session/{session_id}/report.md")
def report_session_markdown(session_id: str):
    payload = build_report_payload(session_id)
    return Response(
        content=payload["report_markdown"],
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="mct-clinician-handoff-{session_id}.md"'
            )
        },
    )


@app.post("/voice-turn")
async def voice_turn(
    audio: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    turn_number: Optional[int] = Form(0),
    phase: Optional[str] = Form(None),
):
    del phase

    total_started = time.perf_counter()
    audio_bytes = await audio.read()
    stt_started = time.perf_counter()
    result = transcribe_audio(audio_bytes)
    stt_ms = elapsed_ms(stt_started)
    transcript = result["text"]
    language = result["language"]
    client_turn_number = int(turn_number or 1)

    if not transcript.strip():
        fallback_phase = determine_phase(client_turn_number)
        return Response(
            content=b"",
            media_type="audio/wav",
            headers={
                "X-Transcript": "",
                "X-Response": "",
                "X-Language": language,
                "X-Crisis": "false",
                "X-Empty": "true",
                "X-Phase": fallback_phase,
                "X-Turn-Number": str(client_turn_number),
                "X-Latency-STT-Ms": stt_ms,
                "X-Latency-Brain-Ms": "0",
                "X-Latency-TTS-Ms": "0",
                "X-Latency-Total-Ms": elapsed_ms(total_started),
            },
        )

    backend_turn_number = get_backend_turn_number(session_id, client_turn_number)
    fallback_phase = determine_phase(backend_turn_number)
    previous_state = get_or_create_session_state(session_id)

    safety_check = check_input(transcript, language)
    if not safety_check["safe"]:
        crisis_phase = "assessment"
        crisis_analysis = normalize_analysis(
            {
                "dominant_process": "unknown",
                "phase_recommendation": crisis_phase,
                "mct_move": "safety_redirect",
                "technique_selected": "none",
                "risk_level": "crisis",
                "safety_flags": ["input_safety_gate"],
                "report_note": "Input safety gate detected crisis or unsafe content.",
                "voice_tone": "concerned",
                "confidence": 1.0,
            },
            crisis_phase,
        )
        updated_state = update_session_state(
            previous_state,
            crisis_analysis,
            crisis_phase,
            backend_turn_number,
        )

        if session_id:
            save_session_state(session_id, updated_state)
            log_turn(
                session_id,
                backend_turn_number,
                transcript,
                safety_check["message"],
                language,
                crisis_phase,
                is_crisis=True,
                rag_chunks=[],
            )
            log_turn_analysis(
                session_id=session_id,
                turn_number=backend_turn_number,
                phase=crisis_phase,
                analysis=crisis_analysis,
                rag_chunks=[],
                user_transcript=transcript,
                assistant_response=safety_check["message"],
            )

        tts_started = time.perf_counter()
        crisis_audio = text_to_speech(safety_check["message"], language=language)
        tts_ms = elapsed_ms(tts_started)
        return Response(
            content=crisis_audio,
            media_type="audio/wav",
            headers={
                "X-Transcript": quote_header(transcript),
                "X-Response": quote_header(safety_check["message"]),
                "X-Language": language,
                "X-Crisis": "true",
                "X-Empty": "false",
                "X-Phase": crisis_phase,
                "X-Turn-Number": str(backend_turn_number),
                "X-Risk-Level": "crisis",
                "X-Technique": "none",
                "X-MCT-Move": "safety_redirect",
                "X-Voice-Tone": "concerned",
                "X-Latency-STT-Ms": stt_ms,
                "X-Latency-Brain-Ms": "0",
                "X-Latency-TTS-Ms": tts_ms,
                "X-Latency-Total-Ms": elapsed_ms(total_started),
            },
        )

    history = get_conversation_history(session_id)
    history.append({"role": "user", "content": transcript})
    history = history[-12:]

    brain_started = time.perf_counter()
    brain_result = run_mct_brain(
        messages=history,
        language=language,
        backend_phase=fallback_phase,
        turn_number=backend_turn_number,
        session_state=previous_state,
    )
    brain_ms = elapsed_ms(brain_started)

    response_text = brain_result["response_text"]
    rag_chunks = brain_result["rag_chunks"]
    brain_phase = brain_result["phase"]
    analysis = brain_result["analysis"]
    updated_state = brain_result["session_state"]

    output_check = check_output(response_text)
    final_response = output_check["text"]
    display_response = get_display_text(final_response)

    history.append({"role": "assistant", "content": display_response})

    if session_id:
        conversation_store[session_id] = history[-12:]
        save_session_state(session_id, updated_state)
        log_turn(
            session_id,
            backend_turn_number,
            transcript,
            display_response,
            language,
            brain_phase,
            rag_chunks=rag_chunks,
        )
        log_turn_analysis(
            session_id=session_id,
            turn_number=backend_turn_number,
            phase=brain_phase,
            analysis=analysis,
            rag_chunks=rag_chunks,
            user_transcript=transcript,
            assistant_response=display_response,
        )

    tts_started = time.perf_counter()
    audio_response = text_to_speech(final_response, language=language)
    tts_ms = elapsed_ms(tts_started)
    return Response(
        content=audio_response,
        media_type="audio/wav",
        headers={
            "X-Transcript": quote_header(transcript),
            "X-Response": quote_header(display_response),
            "X-Language": language,
            "X-Crisis": "false",
            "X-Empty": "false",
            "X-Phase": brain_phase,
            "X-Turn-Number": str(backend_turn_number),
            "X-Risk-Level": analysis.get("risk_level", "none"),
            "X-Technique": analysis.get("technique_selected", "none"),
            "X-Dominant-Process": analysis.get("dominant_process", "unknown"),
            "X-MCT-Move": analysis.get("mct_move", "process_reflection"),
            "X-Voice-Tone": analysis.get("voice_tone", "warm"),
            "X-Latency-STT-Ms": stt_ms,
            "X-Latency-Brain-Ms": brain_ms,
            "X-Latency-TTS-Ms": tts_ms,
            "X-Latency-Total-Ms": elapsed_ms(total_started),
        },
    )


@app.websocket("/ws/chat")
async def chat_websocket(websocket: WebSocket):
    await websocket.accept()

    conversation_history: list[dict[str, str]] = []
    current_language = "en"
    ws_turn_count = 0
    ws_state = get_default_session_state()

    print("Client connected")

    try:
        while True:
            payload = json.loads(await websocket.receive_text())
            user_message = payload.get("message", "")
            current_language = payload.get("language", current_language)

            if not user_message.strip():
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "empty",
                            "message": "",
                            "language": current_language,
                        }
                    )
                )
                continue

            ws_turn_count += 1
            fallback_phase = determine_phase(ws_turn_count)
            safety_check = check_input(user_message, current_language)

            if not safety_check["safe"]:
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "crisis",
                            "message": safety_check["message"],
                            "language": current_language,
                            "phase": "assessment",
                            "turn_number": ws_turn_count,
                            "risk_level": "crisis",
                            "mct_move": "safety_redirect",
                            "voice_tone": "concerned",
                        }
                    )
                )
                continue

            conversation_history.append({"role": "user", "content": user_message})
            conversation_history = conversation_history[-12:]

            brain_result = run_mct_brain(
                messages=conversation_history,
                language=current_language,
                backend_phase=fallback_phase,
                turn_number=ws_turn_count,
                session_state=ws_state,
            )

            output_check = check_output(brain_result["response_text"])
            final_response = output_check["text"]
            display_response = get_display_text(final_response)
            analysis = brain_result["analysis"]
            ws_state = brain_result["session_state"]
            current_phase = brain_result["phase"]

            conversation_history.append(
                {"role": "assistant", "content": display_response}
            )

            await websocket.send_text(
                json.dumps(
                    {
                        "type": "response",
                        "message": display_response,
                        "language": current_language,
                        "phase": current_phase,
                        "turn_number": ws_turn_count,
                        "risk_level": analysis.get("risk_level", "none"),
                        "dominant_process": analysis.get(
                            "dominant_process", "unknown"
                        ),
                        "technique": analysis.get("technique_selected", "none"),
                        "mct_move": analysis.get("mct_move", "process_reflection"),
                        "voice_tone": analysis.get("voice_tone", "warm"),
                    }
                )
            )

    except WebSocketDisconnect:
        print("Client disconnected")
