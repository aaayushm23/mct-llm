import os
import uuid
from datetime import datetime

from sqlmodel import SQLModel, Session as DBSession, create_engine, select

from backend.session.models import SessionTurn, Session

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./mct_sessions.db")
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