from sqlmodel import SQLModel, Field
from datetime import datetime
from typing import Optional

class SessionTurn(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(index=True)
    turn_number: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    user_transcript: str
    assistant_response: str
    language: str = Field(default="en")
    phase: str = Field(default="assessment")
    is_crisis: bool = Field(default=False)
    rag_chunks_used: Optional[str] = None  # JSON string of chunk IDs

class Session(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(index=True, unique=True)
    started_at: datetime = Field(default_factory=datetime.utcnow)
    ended_at: Optional[datetime] = None
    participant_code: Optional[str] = None  # anonymized ID for study
    total_turns: int = Field(default=0)
    language: str = Field(default="en")
    had_crisis: bool = Field(default=False)


class SessionStateRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(index=True, unique=True)
    state_json: str
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class SessionTurnAnalysis(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(index=True)
    turn_number: int = Field(index=True)
    phase: str = Field(default="assessment")
    risk_level: str = Field(default="none")
    dominant_process: str = Field(default="unknown")
    mct_move: str = Field(default="process_reflection")
    technique: str = Field(default="none")
    voice_tone: str = Field(default="warm")
    report_note: Optional[str] = None
    analysis_json: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
