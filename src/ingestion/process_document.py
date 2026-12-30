
from pathlib import Path

from src.ingestion.document_loader import load_document
from src.ingestion.text_cleaner import clean_text


def process_document(file_path: str) -> list[dict]:
    """
    Extract and clean text from a contract document.

    Returns cleaned text along with its source metadata.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    # Extract document content
    extracted_records = load_document(str(path))

    if not extracted_records:
        raise ValueError(
            f"No readable text found in document: {path.name}"
        )

    processed_records = []

    for record in extracted_records:

        # Clean extracted text
        cleaned_content = clean_text(record["text"])

        if not cleaned_content:
            continue

        # Preserve original metadata
        processed_record = {
            **record,
            "text": cleaned_content,
            "character_count": len(cleaned_content)
        }

        processed_records.append(processed_record)

    if not processed_records:
        raise ValueError(
            f"No usable text found after cleaning: {path.name}"
        )

    return processed_records


if __name__ == "__main__":

    document_path = "data/raw/sample_contract.pdf"

    try:
        records = process_document(document_path)

        print("\nDOCUMENT PROCESSING SUCCESSFUL")
        print("-" * 50)

        for record in records:
            print(f"Source: {record['source']}")
            print(f"Characters: {record['character_count']}")

            if "page" in record:
                print(f"Page: {record['page']}")

            print("\nText Preview:")
            print(record["text"][:500])
            print("-" * 50)

    except (FileNotFoundError, ValueError) as error:
        print(f"Processing failed: {error}")
