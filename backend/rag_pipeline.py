
from backend.document_loader import load_document
from backend.text_cleaner import clean_document_text
from backend.chunking import chunk_document
from backend.embeddings import generate_embeddings
from backend.vector_store import VectorStore
from backend.retriever import Retriever
from backend.generator import generate_answer


class RAGPipeline:
    """
    Main orchestration layer for the HR Policy Assistant.
    """

    def __init__(self, api_key):
        self.api_key = api_key

        self.vector_store = VectorStore(dimension=384)

        self.retriever = Retriever(
            self.vector_store,
            top_k=4
        )

    def add_document(self, uploaded_file):
        """
        Extract, clean, chunk, embed and index a document.
        """

        # 1. Extract text
        raw_text = load_document(uploaded_file)

        if not raw_text.strip():
            raise ValueError(
                f"No readable text found in {uploaded_file.name}."
            )

        # 2. Clean text
        cleaned_text = clean_document_text(raw_text)

        # 3. Create page-aware chunks
        chunk_records = chunk_document(cleaned_text)

        if not chunk_records:
            raise ValueError("No text chunks were generated.")

        # 4. Extract chunk text for embeddings
        chunks = [
            item["text"]
            for item in chunk_records
        ]

        # 5. Generate embeddings
        embeddings = generate_embeddings(chunks)

        # 6. Prepare source metadata
        metadata = [
            {
                "source": uploaded_file.name,
                "page": (
                    item["page"]
                    if item["page"] is not None
                    else "Not available"
                )
            }
            for item in chunk_records
        ]

        # 7. Store chunks and metadata
        self.vector_store.add_documents(
            chunks,
            embeddings,
            metadata
        )

        return len(chunks)

    def ask_question(self, question):
        """
        Retrieve relevant information and generate an answer.
        """

        if self.vector_store.count() == 0:
            return {
                "answer": "Please upload HR policy documents first.",
                "sources": []
            }

        # 1. Retrieve relevant context
        context, results = self.retriever.retrieve_context(
            question
        )

        # 2. Generate answer using Groq
        answer = generate_answer(
            question,
            context,
            self.api_key
        )

        # 3. Prepare source references
        sources = [
            {
                "document": item["metadata"].get(
                    "source",
                    "Unknown document"
                ),
                "page": item["metadata"].get(
                    "page",
                    "Not available"
                ),
                "score": round(item["score"], 4),
                "text": item["text"]
            }
            for item in results
        ]

        return {
            "answer": answer,
            "sources": sources
        }

    def clear_documents(self):
        """
        Remove all indexed documents.
        """
        self.vector_store.clear()
