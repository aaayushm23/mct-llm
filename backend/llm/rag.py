import chromadb
from chromadb.utils import embedding_functions

from backend.config import settings

client = chromadb.PersistentClient(path=settings.chroma_path)

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=settings.embedding_model,
    local_files_only=settings.local_only,
)

collection = client.get_or_create_collection(
    name="mct_knowledge",
    embedding_function=embedding_fn
)

def retrieve_mct_context(query: str, n_results: int | None = None) -> tuple[str, list[str]]:
    """
    Returns:
        context: str  — joined chunks for injection into system prompt
        chunks:  list[str] — raw individual chunks for logging
    """
    if not query.strip() or collection.count() == 0:
        return "", []

    n_results = n_results or settings.rag_results
    safe_n_results = min(n_results, collection.count())
    results = collection.query(
        query_texts=[query],
        n_results=safe_n_results
    )
    chunks = results.get("documents", [[]])[0] or []
    ids = results.get("ids", [[]])[0] or []
    context = "\n\n---\n\n".join(chunk[:900] for chunk in chunks)
    print(f"RAG retrieved {len(chunks)} chunks {ids} for: '{query[:50]}'")
    return context, ids
