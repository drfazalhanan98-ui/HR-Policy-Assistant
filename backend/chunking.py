
def chunk_text(text, chunk_size=400, overlap=60):
    """
    Divide document text into smaller overlapping chunks.

    Parameters:
        text (str): Cleaned document text.
        chunk_size (int): Maximum words per chunk.
        overlap (int): Number of overlapping words.

    Returns:
        list: List of text chunks.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def chunk_document(text):
    """
    Create chunks using the default RAG settings.
    """
    return chunk_text(
        text,
        chunk_size=400,
        overlap=60
    )
