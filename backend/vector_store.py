
import faiss
import numpy as np


class VectorStore:
    """
    FAISS-based vector database for HR policy documents.
    """

    def __init__(self, dimension=384):
        self.dimension = dimension

        # Inner product supports cosine similarity
        # because our embeddings are normalized.
        self.index = faiss.IndexFlatIP(dimension)

        # Store original text and source metadata.
        self.documents = []

    def add_documents(self, chunks, embeddings, metadata=None):
        """
        Add document chunks and their embeddings.
        """

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        if not chunks:
            return

        vectors = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain invalid values.")

        faiss.normalize_L2(vectors)

        if metadata is None:
            metadata = [{} for _ in chunks]

        if len(metadata) != len(chunks):
            raise ValueError(
                "Number of metadata records must match chunks."
            )

        self.index.add(vectors)

        for chunk, source in zip(chunks, metadata):
            self.documents.append({
                "text": chunk,
                "metadata": source
            })

    def search(self, query_embedding, top_k=4):
        """
        Retrieve the most relevant document chunks.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index.ntotal == 0:
            return []

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_vector.shape[1] != self.dimension:
            raise ValueError("Invalid query embedding dimensions.")

        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding contains invalid values.")

        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            result = self.documents[idx].copy()
            result["score"] = float(score)

            results.append(result)

        return results

    def clear(self):
        """Remove all stored documents and vectors."""

        self.index.reset()
        self.documents = []

    def count(self):
        """Return the number of stored chunks."""

        return self.index.ntotal
