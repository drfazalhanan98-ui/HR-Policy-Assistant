
from sentence_transformers import SentenceTransformer
import numpy as np


# Initial embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None


def get_embedding_model():
    """
    Load the embedding model once and reuse it.
    """
    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def generate_embeddings(texts):
    """
    Convert a list of text chunks into numerical vectors.
    """

    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embeddings, dtype=np.float32)


def generate_query_embedding(question):
    """
    Convert a user question into an embedding vector.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    embeddings = generate_embeddings([question])

    return embeddings[0]
