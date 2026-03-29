import chromadb
from chromadb.utils import embedding_functions
import os
import glob

# Setup ChromaDB
client = chromadb.PersistentClient(path="./knowledge/chroma_db")

# Use sentence-transformers for embeddings
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Create or get collection
collection = client.get_or_create_collection(
    name="mct_knowledge",
    embedding_function=embedding_fn
)

def ingest_markdown_file(filepath: str):
    with open(filepath, "r") as f:
        content = f.read()
    
    # Split by ## headings into chunks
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
    
    # Add to ChromaDB
    filename = os.path.basename(filepath)
    for i, chunk in enumerate(chunks):
        if len(chunk) > 50:  # skip tiny chunks
            collection.upsert(
                documents=[chunk],
                ids=[f"{filename}_{i}"],
                metadatas=[{"source": filename, "chunk": i}]
            )
            print(f"  Ingested chunk {i}: {chunk[:60]}...")

# Ingest all markdown files
print("Ingesting MCT knowledge base...")
for filepath in glob.glob("knowledge/mct_protocols/*.md"):
    print(f"\nProcessing {filepath}...")
    ingest_markdown_file(filepath)

print(f"\nDone! Total documents: {collection.count()}")