
from backend.embeddings import generate_query_embedding


class Retriever:
    """
    Retrieve relevant HR policy information
    using semantic similarity search.
    """

    def __init__(self, vector_store, top_k=4):
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, question):
        """
        Convert the question into an embedding
        and retrieve relevant document chunks.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        # Step 1: Generate question embedding
        query_embedding = generate_query_embedding(question)

        # Step 2: Search FAISS vector database
        results = self.vector_store.search(
            query_embedding,
            top_k=self.top_k
        )

        # Step 3: Return retrieved documents
        return results

    def retrieve_context(self, question):
        """
        Combine retrieved chunks into context
        for the language model.
        """

        results = self.retrieve(question)

        if not results:
            return "", []

        context_parts = []

        for number, result in enumerate(results, start=1):
            metadata = result.get("metadata", {})

            source = metadata.get(
                "source",
                "Unknown document"
            )

            page = metadata.get("page", "Not specified")

            context_parts.append(
                f"[Source {number}: {source}, Page: {page}]\n"
                f"{result['text']}"
            )

        context = "\n\n".join(context_parts)

        return context, results
