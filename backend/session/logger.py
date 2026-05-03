import uuid
import json
from datetime import datetime
from typing import Any

from sqlmodel import SQLModel, Session as DBSession, create_engine, select

from backend.config import settings
from backend.session.models import SessionTurn, Session, SessionStateRecord, SessionTurnAnalysis

DATABASE_URL = settings.database_url
engine = create_engine(DATABASE_URL, echo=False)

def init_db():
    SQLModel.metadata.create_all(engine)
    print("Database ready!")

def create_session(participant_code: str = None) -> str:
    session_id = str(uuid.uuid4())
    with DBSession(engine) as db:
        session = Session(
            session_id=session_id,
            participant_code=participant_code
        )
        db.add(session)
        db.commit()
    return session_id

def log_turn(
    session_id: str,
    turn_number: int,
    user_transcript: str,
    assistant_response: str,
    language: str = "en",
    phase: str = "assessment",
    is_crisis: bool = False,
    rag_chunks: list = None
):
    with DBSession(engine) as db:
        turn = SessionTurn(
            session_id=session_id,
            turn_number=turn_number,
            user_transcript=user_transcript,
            assistant_response=assistant_response,
            language=language,
            phase=phase,
            is_crisis=is_crisis,
            rag_chunks_used=str(rag_chunks) if rag_chunks else None
        )
        db.add(turn)

        # Update session stats
        session = db.exec(select(Session).where(Session.session_id == session_id)).first()
        if session:
            session.total_turns = turn_number
            session.language = language
            if is_crisis:
                session.had_crisis = True
            db.add(session)

        db.commit()

def end_session(session_id: str):
    with DBSession(engine) as db:
        session = db.exec(select(Session).where(Session.session_id == session_id)).first()
        if session:
            session.ended_at = datetime.utcnow()
            db.add(session)
            db.commit()

def get_session_turns(session_id: str) -> list:
    with DBSession(engine) as db:
        turns = db.exec(
            select(SessionTurn)
            .where(SessionTurn.session_id == session_id)
            .order_by(SessionTurn.turn_number)
        ).all()
        return [t.model_dump() for t in turns]


def save_session_state(session_id: str, state: dict[str, Any]):
    with DBSession(engine) as db:
        record = db.exec(
            select(SessionStateRecord).where(SessionStateRecord.session_id == session_id)
        ).first()
        state_json = json.dumps(state, ensure_ascii=False)
        if record:
            record.state_json = state_json
            record.updated_at = datetime.utcnow()
        else:
            record = SessionStateRecord(session_id=session_id, state_json=state_json)
        db.add(record)
        db.commit()


def get_saved_session_state(session_id: str) -> dict[str, Any] | None:
    with DBSession(engine) as db:
        record = db.exec(
            select(SessionStateRecord).where(SessionStateRecord.session_id == session_id)
        ).first()
        if not record:
            return None
        try:
            return json.loads(record.state_json)
        except Exception:
            return None


def log_turn_analysis(
    session_id: str,
    turn_number: int,
    phase: str,
    analysis: dict[str, Any],
    rag_chunks: list[str],
    user_transcript: str,
    assistant_response: str,
):
    payload = {
        "turn_number": turn_number,
        "phase": phase,
        "analysis": analysis,
        "rag_chunks": rag_chunks,
        "user_transcript": user_transcript,
        "assistant_response": assistant_response,
        "report_note": analysis.get("report_note", ""),
    }
    with DBSession(engine) as db:
        row = SessionTurnAnalysis(
            session_id=session_id,
            turn_number=turn_number,
            phase=phase,
            risk_level=analysis.get("risk_level", "none"),
            dominant_process=analysis.get("dominant_process", "unknown"),
            mct_move=analysis.get("mct_move", "process_reflection"),
            technique=analysis.get("technique_selected", "none"),
            voice_tone=analysis.get("voice_tone", "warm"),
            report_note=analysis.get("report_note") or None,
            analysis_json=json.dumps(payload, ensure_ascii=False),
        )
        db.add(row)
        db.commit()


def get_turn_analysis(session_id: str) -> list[dict[str, Any]]:
    with DBSession(engine) as db:
        rows = db.exec(
            select(SessionTurnAnalysis)
            .where(SessionTurnAnalysis.session_id == session_id)
            .order_by(SessionTurnAnalysis.turn_number)
        ).all()

    output: list[dict[str, Any]] = []
    for row in rows:
        try:
            payload = json.loads(row.analysis_json)
        except Exception:
            payload = {}
        payload.setdefault("turn_number", row.turn_number)
        payload.setdefault("phase", row.phase)
        payload.setdefault("risk_level", row.risk_level)
        payload.setdefault("dominant_process", row.dominant_process)
        payload.setdefault("mct_move", row.mct_move)
        payload.setdefault("technique", row.technique)
        payload.setdefault("voice_tone", row.voice_tone)
        payload.setdefault("report_note", row.report_note)
        output.append(payload)
    return output
