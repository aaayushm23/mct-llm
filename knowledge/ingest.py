"""
Ingest MCT protocol markdown files into ChromaDB.

Run once (or re-run to refresh):
  cd /path/to/mct-llm && python knowledge/ingest.py

Uses all-mpnet-base-v2 embeddings (768-dim) — must match backend/llm/rag.py.
"""
import chromadb
from chromadb.utils import embedding_functions
import os
import glob

CHROMA_PATH = os.getenv("CHROMA_PATH", "./knowledge/chroma_db")
PROTOCOLS_GLOB = "knowledge/mct_protocols/*.md"

client = chromadb.PersistentClient(path=CHROMA_PATH)

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-mpnet-base-v2"
)

# Delete existing collection so model change takes effect cleanly
try:
    client.delete_collection("mct_knowledge")
    print("Deleted existing mct_knowledge collection (re-ingesting with mpnet embeddings)")
except Exception:
    pass

collection = client.get_or_create_collection(
    name="mct_knowledge",
    embedding_function=embedding_fn
)


def ingest_markdown_file(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    chunks = []
    current_chunk = ""
    for line in content.split("\n"):
        if line.startswith("## ") and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = line + "\n"
        else:
            current_chunk += line + "\n"
    if current_chunk:
        chunks.append(current_chunk.strip())

    filename = os.path.basename(filepath)
    ingested = 0
    for i, chunk in enumerate(chunks):
        if len(chunk) > 50:
            collection.upsert(
                documents=[chunk],
                ids=[f"{filename}_{i}"],
                metadatas=[{"source": filename, "chunk": i}]
            )
            ingested += 1
            print(f"  [{filename}] chunk {i}: {chunk[:60]}...")
    return ingested


print("Ingesting MCT knowledge base (all-mpnet-base-v2)...")
total = 0
for filepath in sorted(glob.glob(PROTOCOLS_GLOB)):
    print(f"\nProcessing {filepath}...")
    total += ingest_markdown_file(filepath)

print(f"\nDone! Total chunks ingested: {total}")
print(f"Collection count: {collection.count()}")
