import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./knowledge/chroma_db")

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="mct_knowledge",
    embedding_function=embedding_fn
)

def retrieve_mct_context(query: str, n_results: int = 2) -> tuple[str, list[str]]:
    """
    Returns:
        context: str  — joined chunks for injection into system prompt
        chunks:  list[str] — raw individual chunks for logging
    """
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )
    chunks = results["documents"][0]
    ids = results["ids"][0]
    context = "\n\n---\n\n".join(chunks)
    print(f"RAG retrieved {len(chunks)} chunks {ids} for: '{query[:50]}'")
    return context, ids