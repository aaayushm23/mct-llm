from sqlmodel import SQLModel, Field
from datetime import datetime
from typing import Optional
import uuid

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
    participant_code: Optional[str] = None
    total_turns: int = Field(default=0)
    language: str = Field(default="en")
    had_crisis: bool = Field(default=False)
    notes_text: Optional[str] = None          # post-session user reflection (feature P)
    locked_language: Optional[str] = None     # user-selected language lock (feature O)
