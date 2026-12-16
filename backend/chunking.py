
import re


def chunk_text(text, chunk_size=400, overlap=60):
    """
    Divide text into overlapping chunks while
    preserving PDF page information.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    # Detect PDF page markers
    page_pattern = r"\[Page\s+(\d+)\]"

    sections = re.split(page_pattern, text)

    page_sections = []

    if len(sections) > 1:
        for i in range(1, len(sections), 2):
            page_number = int(sections[i])
            page_text = sections[i + 1].strip()

            page_sections.append((page_number, page_text))
    else:
        # DOCX and TXT: physical page numbers unavailable
        page_sections.append((None, text.strip()))

    chunks = []

    for page_number, page_text in page_sections:

        words = page_text.split()

        if not words:
            continue

        start = 0

        while start < len(words):
            end = start + chunk_size

            chunk = " ".join(words[start:end])

            chunks.append({
                "text": chunk,
                "page": page_number
            })

            if end >= len(words):
                break

            start = end - overlap

    return chunks


def chunk_document(text):
    """
    Create page-aware chunks using default RAG settings.
    """
    return chunk_text(
        text,
        chunk_size=400,
        overlap=60
    )
