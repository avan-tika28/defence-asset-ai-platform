
from pathlib import Path
import json
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs" / "knowledge_base"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "document_chunks.json"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


def read_documents():
    documents = []

    for file_path in DOCS_DIR.iterdir():

        if file_path.suffix.lower() == ".txt":
            text = file_path.read_text(encoding="utf-8")

            documents.append({
                "source": file_path.name,
                "page": None,
                "text": text
            })

        elif file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""

                if text.strip():
                    documents.append({
                        "source": file_path.name,
                        "page": page_number,
                        "text": text
                    })

    return documents


def create_chunks(documents):
    chunks = []

    for document in documents:
        text = document["text"]
        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "source": document["source"],
                    "page": document["page"],
                    "text": chunk_text
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def main():
    print("Reading knowledge documents...")

    documents = read_documents()

    if not documents:
        print("No TXT or PDF documents found!")
        return

    chunks = create_chunks(documents)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("\nDOCUMENT PROCESSING COMPLETED!")
    print("Documents found:", len(documents))
    print("Text chunks created:", len(chunks))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
