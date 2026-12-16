import re


def chunk_text(text, chunk_size=400, overlap=60):
    """
    Divide text into chunks and preserve PDF page metadata.

    PDF extraction inserts markers such as [Page 1] and [Page 2].
    Each page is split independently so every chunk receives the
    correct physical PDF page number.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    # Find every page marker, even if whitespace around it varies.
    page_pattern = re.compile(r"\[Page\s+(\d+)\]", re.IGNORECASE)
    matches = list(page_pattern.finditer(text))

    page_sections = []

    if matches:
        for index, match in enumerate(matches):
            page_number = int(match.group(1))
            content_start = match.end()

            if index + 1 < len(matches):
                content_end = matches[index + 1].start()
            else:
                content_end = len(text)

            page_text = text[content_start:content_end].strip()
            page_sections.append((page_number, page_text))
    else:
        # TXT and DOCX files do not provide reliable physical page numbers.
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
    """Create page-aware chunks using the default RAG settings."""
    return chunk_text(
        text,
        chunk_size=400,
        overlap=60
    )
