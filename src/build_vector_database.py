
from pathlib import Path
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "document_chunks.json"
INDEX_FILE = BASE_DIR / "models" / "knowledge_index.faiss"
METADATA_FILE = BASE_DIR / "models" / "knowledge_metadata.joblib"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print("Loading document chunks...")

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No document chunks found!")
        return

    print("Loading Sentence Transformer model...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    print("Building FAISS index...")
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_FILE))
    joblib.dump(chunks, METADATA_FILE)

    print("\nVECTOR DATABASE CREATED SUCCESSFULLY!")
    print("Total vectors:", index.ntotal)
    print("Embedding dimensions:", dimension)
    print("FAISS index saved:", INDEX_FILE)
    print("Metadata saved:", METADATA_FILE)


if __name__ == "__main__":
    main()
