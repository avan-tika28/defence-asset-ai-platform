
from pathlib import Path
import faiss
import joblib
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = Path(__file__).resolve().parent.parent

INDEX_FILE = BASE_DIR / "models" / "knowledge_index.faiss"
METADATA_FILE = BASE_DIR / "models" / "knowledge_metadata.joblib"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL = "google/flan-t5-small"

SIMILARITY_THRESHOLD = 0.20


class RAGAssistant:

    def __init__(self):
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        print("Loading FAISS database...")
        self.index = faiss.read_index(str(INDEX_FILE))
        self.chunks = joblib.load(METADATA_FILE)

        print("Loading answer generation model...")
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(
            GENERATION_MODEL
        )

        self.generator.eval()

        print("RAG Assistant is ready!")

    def ask_question(self, question, top_k=2):

        question_embedding = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(
            question_embedding, top_k
        )

        context_parts = []
        sources = []

        # Retrieve relevant document chunks
        for score, idx in zip(scores[0], indices[0]):

            if idx == -1 or score < SIMILARITY_THRESHOLD:
                continue

            chunk = self.chunks[idx]
            context_parts.append(chunk["text"])

            source = chunk["source"]

            if chunk["page"] is not None:
                source += f", page {chunk['page']}"

            if source not in sources:
                sources.append(source)

        # Handle questions without relevant documents
        if not context_parts:

            answer = (
                "The provided documents do not contain this information."
            )

            return {
                "question": question,
                "answer": answer,
                "sources": []
            }

        context = "\n".join(context_parts)

        # Prepare prompt for FLAN-T5
        prompt = f"""
Answer the question using only the information in the context.
Do not add outside information.
If the answer is not available, say:
The provided documents do not contain this information.

Context:
{context}

Question:
{question}

Answer:
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        # Generate natural-language answer
        with torch.no_grad():

            outputs = self.generator.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False
            )

        answer = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        ).strip()

        # Handle empty or meaningless answers
        if not answer or not answer.strip(".!? "):

            answer = (
                "The provided documents do not contain this information."
            )

        # Display result in terminal
        print("\nQUESTION:", question)
        print("\nGENERATED ANSWER:")
        print(answer)

        print("\nSOURCES:")
        for source in sources:
            print("-", source)

        # Return result for FastAPI
        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }


if __name__ == "__main__":

    assistant = RAGAssistant()

    print("\nDEFENCE ASSET KNOWLEDGE ASSISTANT")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nAsk your question: ")

        if question.lower().strip() == "exit":
            print("Assistant stopped.")
            break

        if question.strip():
            result = assistant.ask_question(question)
            print("\nAPI-STYLE RESPONSE:")
            print(result)
