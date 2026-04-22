import os
import chromadb
from chromadb.utils import embedding_functions

_chroma_path = os.getenv("CHROMA_PATH", "./knowledge/chroma_db")
client = chromadb.PersistentClient(path=_chroma_path)

# all-mpnet-base-v2: 768-dim, stronger semantic retrieval than MiniLM-L6
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-mpnet-base-v2"
)

collection = client.get_or_create_collection(
    name="mct_knowledge",
    embedding_function=embedding_fn
)


def retrieve_mct_context(query: str, n_results: int = 3) -> tuple[str, list[str]]:
    """
    Retrieve the top-n MCT knowledge chunks for the given query.

    Args:
        query:     Embedding query (ideally clinical rewrite of user utterance)
        n_results: Number of chunks to retrieve (default 3, up from 2)

    Returns:
        context (str)      — joined chunks for injection into system prompt
        chunk_ids (list)   — raw IDs for logging
    """
    if collection.count() == 0:
        print("RAG: knowledge base is empty — run knowledge/ingest.py first")
        return "", []

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count())
    )
    chunks = results["documents"][0]
    ids = results["ids"][0]
    context = "\n\n---\n\n".join(chunks)
    print(f"RAG retrieved {len(chunks)} chunks {ids} for: '{query[:60]}'")
    return context, ids
