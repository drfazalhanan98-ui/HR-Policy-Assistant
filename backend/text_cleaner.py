
import re


def clean_text(text):
    """
    Clean extracted document text while preserving
    meaningful paragraph and page boundaries.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the beginning and end of lines
    lines = [
        line.strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_document_text(text):
    """
    Prepare extracted document text for RAG processing.
    """
    return clean_text(text)
