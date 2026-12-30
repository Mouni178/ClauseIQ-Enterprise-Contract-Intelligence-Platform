
from pathlib import Path

from src.ingestion.document_loader import load_document


def test_document_loader():
    test_folder = Path("data/raw")

    files = list(test_folder.glob("*.pdf"))
    files += list(test_folder.glob("*.docx"))

    if not files:
        print("No PDF or DOCX files found in data/raw.")
        return

    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        records = load_document(str(file_path))

        print(f"Extracted records: {len(records)}")

        for record in records[:2]:
            print("\nSource:", record["source"])
            print("Text preview:", record["text"][:300])

            if "page" in record:
                print("Page:", record["page"])

            if "paragraph" in record:
                print("Paragraph:", record["paragraph"])


if __name__ == "__main__":
    test_document_loader()
