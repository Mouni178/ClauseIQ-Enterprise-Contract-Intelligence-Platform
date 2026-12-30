
from pathlib import Path
import pymupdf # PyMuPDF
from docx import Document


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract text from every page of a PDF contract.

    Returns:
        A list containing page text and source metadata.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "text": text,
                    "source": path.name,
                    "page": page_number,
                    "file_type": "pdf"
                })

    return pages


def load_docx(file_path: str) -> list[dict]:
    """
    Extract text from paragraphs in a DOCX contract.

    DOCX page numbers are not reliably available through
    python-docx, so paragraph numbers are preserved instead.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    document = Document(path)
    paragraphs = []

    for paragraph_number, paragraph in enumerate(
        document.paragraphs, start=1
    ):
        text = paragraph.text.strip()

        if text:
            paragraphs.append({
                "text": text,
                "source": path.name,
                "paragraph": paragraph_number,
                "file_type": "docx"
            })

    return paragraphs


def load_document(file_path: str) -> list[dict]:
    """
    Automatically identify and load a supported document.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(str(path))

    elif extension == ".docx":
        return load_docx(str(path))

    else:
        raise ValueError(
            "Unsupported file format. Please upload a PDF or DOCX file."
        )


if __name__ == "__main__":
    print("Document Loader module is ready.")
