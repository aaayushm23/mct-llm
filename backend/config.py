import os
from dataclasses import dataclass


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_model: str = os.getenv("LLM_MODEL", "qwen3:8b")
    stt_model: str = os.getenv("STT_MODEL", "small")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    chroma_path: str = os.getenv("CHROMA_PATH", "./knowledge/chroma_db")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./mct_sessions.db")
    assessment_turns: int = int(os.getenv("ASSESSMENT_TURNS", "4"))
    intervention_turns: int = int(os.getenv("INTERVENTION_TURNS", "12"))
    critic_enabled: bool = _as_bool(os.getenv("MCT_ENABLE_CRITIC"), True)
    local_only: bool = _as_bool(os.getenv("LOCAL_ONLY"), True)


settings = Settings()
