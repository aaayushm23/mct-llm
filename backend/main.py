from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from backend.llm.engine import get_llm_response, get_display_text
from backend.stt.transcribe import transcribe_audio
from backend.tts.synthesize import text_to_speech
from backend.safety.input_gate import check_input
from backend.safety.output_gate import check_output
from backend.session.logger import init_db, create_session, log_turn, end_session, get_session_turns
import json, urllib.parse, os
from typing import Optional

app = FastAPI(title="MCT-LLM Backend")

# Fix #6: CORS locked to localhost only — no wildcard for user study
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

conversation_store: dict[str, list] = {}

@app.on_event("startup")
def on_startup():
    init_db()

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def get_config():
    return {
        "assessment_turns": int(os.getenv("ASSESSMENT_TURNS", "3")),
        "intervention_turns": int(os.getenv("INTERVENTION_TURNS", "10")),
        "critic_enabled": os.getenv("MCT_ENABLE_CRITIC", "true").lower() == "true",
        "llm_model": os.getenv("LLM_MODEL", "llama3.1:8b"),
        "stt_model": os.getenv("STT_MODEL", "medium"),
        "ollama_host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        "chroma_path": os.getenv("CHROMA_PATH", "./knowledge/chroma_db"),
    }

@app.post("/session/start")
def start_session(
    participant_code: Optional[str] = None,
    voice: Optional[str] = "female"
):
    session_id = create_session(participant_code)
    conversation_store[session_id] = []
    print(f"Session started: {session_id} | participant: {participant_code} | voice: {voice}")
    return {"session_id": session_id}

@app.post("/session/{session_id}/end")
def finish_session(session_id: str):
    end_session(session_id)
    if session_id in conversation_store:
        del conversation_store[session_id]
    print(f"Session ended: {session_id}")
    return {"status": "ended"}

@app.get("/session/{session_id}/export")
def export_session(session_id: str):
    turns = get_session_turns(session_id)
    return {"session_id": session_id, "turns": turns}

@app.post("/voice-turn")
async def voice_turn(
    audio: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    turn_number: Optional[int] = Form(0),
    phase: Optional[str] = Form("assessment")
):
    # Step 1: transcribe
    audio_bytes = await audio.read()
    result = transcribe_audio(audio_bytes)
    transcript = result["text"]
    language = result["language"]

    # Skip empty transcripts
    if not transcript.strip():
        return Response(
            content=b"",
            media_type="audio/wav",
            headers={
                "X-Transcript": "",
                "X-Response": "",
                "X-Language": language,
                "X-Crisis": "false",
                "X-Empty": "true"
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
                is_crisis=True,
                rag_chunks=[]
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
                "X-Empty": "false"
            }
        )

    # Step 3: get conversation history
    if session_id and session_id in conversation_store:
        history = conversation_store[session_id]
    else:
        history = []

    history.append({"role": "user", "content": transcript})

    # Keep last 10 turns — faster inference, sufficient therapeutic context
    if len(history) > 10:
        history = history[-10:]

    # Step 4: LLM — fix #7: phase now passed through to system prompt
    response_text, rag_chunks = get_llm_response(history, language, phase=phase)

    # Step 5: output safety gate
    output_check = check_output(response_text)
    final_response = output_check["text"]

    # Step 6: display text has tags stripped
    display_response = get_display_text(final_response)

    # Step 7: add assistant response to history (clean version)
    history.append({"role": "assistant", "content": display_response})

    if session_id:
        conversation_store[session_id] = history

    # Step 8: log turn
    if session_id:
        log_turn(
            session_id, turn_number, transcript,
            display_response, language, phase,
            rag_chunks=rag_chunks
        )

    # Step 9: TTS with language — emotion tags processed inside synthesize.py
    audio_response = text_to_speech(final_response, language=language)

    return Response(
        content=audio_response,
        media_type="audio/wav",
        headers={
            "X-Transcript": urllib.parse.quote(transcript),
            "X-Response": urllib.parse.quote(display_response),
            "X-Language": language,
            "X-Crisis": "false",
            "X-Empty": "false"
        }
    )

@app.websocket("/ws/chat")
async def chat_websocket(websocket: WebSocket):
    await websocket.accept()
    conversation_history = []
    current_language = "en"
    current_phase = "assessment"
    print("Client connected")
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
            if len(conversation_history) > 10:
                conversation_history = conversation_history[-10:]

            # Fix #7: phase passed to LLM in WebSocket handler too
            response_text, rag_chunks = get_llm_response(
                conversation_history, current_language, phase=current_phase
            )
            output_check = check_output(response_text)
            final_response = output_check["text"]
            display_response = get_display_text(final_response)

            conversation_history.append({"role": "assistant", "content": display_response})

            await websocket.send_text(json.dumps({
                "type": "response",
                "message": display_response,
                "language": current_language
            }))
    except WebSocketDisconnect:
        print("Client disconnected")