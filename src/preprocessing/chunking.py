
from typing import Any


def create_chunks(
    records: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[dict[str, Any]]:
    """
    Divide processed contract records into overlapping chunks.

    Each chunk retains its original document metadata.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks = []
    global_chunk_id = 0

    for record in records:

        text = record["text"].strip()

        if not text:
            continue

        start = 0
        text_length = len(text)

        while start < text_length:

            end = min(start + chunk_size, text_length)

            # Try to avoid splitting in the middle of a word.
            if end < text_length:
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunk = {
                    "chunk_id": global_chunk_id,
                    "text": chunk_text,
                    "source": record["source"],
                    "file_type": record["file_type"],
                    "character_count": len(chunk_text)
                }

                # Preserve PDF page or DOCX paragraph metadata.
                if "page" in record:
                    chunk["page"] = record["page"]

                if "paragraph" in record:
                    chunk["paragraph"] = record["paragraph"]

                chunks.append(chunk)
                global_chunk_id += 1

            if end >= text_length:
                break

            next_start = max(start + 1, end - chunk_overlap)

            start = next_start

    return chunks


if __name__ == "__main__":

    sample_records = [
        {
            "text": (
                "The customer shall pay ₹50,000 within 30 days. "
                "Both parties must protect confidential information. "
                "Either party may terminate this agreement with "
                "30 days written notice."
            ),
            "source": "sample_contract.pdf",
            "file_type": "pdf",
            "page": 1
        }
    ]

    chunks = create_chunks(
        sample_records,
        chunk_size=100,
        chunk_overlap=20
    )

    for chunk in chunks:
        print(f"\nChunk ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk.get('page')}")
        print(f"Text: {chunk['text']}")
        print(f"Characters: {chunk['character_count']}")
