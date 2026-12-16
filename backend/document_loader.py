
import fitz
from docx import Document
import io


def extract_text_from_pdf(file):
    """Extract text from a PDF file."""
    text = ""

    pdf_document = fitz.open(
        stream=file.read(),
        filetype="pdf"
    )

    for page_number, page in enumerate(pdf_document):
        page_text = page.get_text()

        if page_text.strip():
            text += (
                f"\n[Page {page_number + 1}]\n"
                f"{page_text}\n"
            )

    pdf_document.close()
    return text


def extract_text_from_docx(file):
    """Extract text from a DOCX file."""
    document = Document(io.BytesIO(file.read()))

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


def extract_text_from_txt(file):
    """Extract text from a TXT file."""
    content = file.read()

    if isinstance(content, bytes):
        return content.decode("utf-8", errors="replace")

    return content


def load_document(file):
    """Identify the document type and extract its text."""
    filename = file.name.lower()

    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file)

    elif filename.endswith(".docx"):
        return extract_text_from_docx(file)

    elif filename.endswith(".txt"):
        return extract_text_from_txt(file)

    else:
        raise ValueError("Unsupported document format.")
