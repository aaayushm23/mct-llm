import os
from dataclasses import dataclass


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _as_csv_tuple(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not value:
        return default
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    return items or default


@dataclass(frozen=True)
class Settings:
    llm_model: str = os.getenv("LLM_MODEL", "llama3.2:3b")
    stt_model: str = os.getenv("STT_MODEL", "small")
    stt_beam_size: int = _as_int(os.getenv("STT_BEAM_SIZE"), 1)
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    chroma_path: str = os.getenv("CHROMA_PATH", "./knowledge/chroma_db")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    rag_results: int = _as_int(os.getenv("RAG_RESULTS"), 1)
    fast_turn_mode: bool = _as_bool(os.getenv("MCT_FAST_TURN_MODE"), True)
    llm_num_ctx: int = _as_int(os.getenv("LLM_NUM_CTX"), 4096)
    llm_num_predict: int = _as_int(os.getenv("LLM_NUM_PREDICT"), 420)
    llm_fast_num_predict: int = _as_int(os.getenv("LLM_FAST_NUM_PREDICT"), 120)
    llm_context_turns: int = _as_int(os.getenv("LLM_CONTEXT_TURNS"), 8)
    ollama_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./mct_sessions.db")
    assessment_turns: int = int(os.getenv("ASSESSMENT_TURNS", "4"))
    intervention_turns: int = int(os.getenv("INTERVENTION_TURNS", "12"))
    critic_enabled: bool = _as_bool(os.getenv("MCT_ENABLE_CRITIC"), True)
    local_only: bool = _as_bool(os.getenv("LOCAL_ONLY"), True)
    cors_origins: tuple[str, ...] = _as_csv_tuple(
        os.getenv("CORS_ORIGINS"),
        ("http://localhost:5173", "http://127.0.0.1:5173"),
    )


settings = Settings()
