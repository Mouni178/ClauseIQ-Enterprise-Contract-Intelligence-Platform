import re
from typing import Any


# Matches numbered contract headings such as:
# 1. PARTIES
# 2. SERVICES
# 3. PAYMENT TERMS
# 3.1 PAYMENT CONDITIONS
SECTION_PATTERN = re.compile(
    r"^\s*(?P<number>\d+(?:\.\d+)*\.?)\s+"
    r"(?P<title>[A-Z][A-Z0-9 &(),/'-]{1,80})\s*$",
    re.MULTILINE
)


def split_into_sections(text: str) -> list[dict[str, str]]:
    """
    Split contract text using numbered section headings.

    Each section retains its heading and content.
    """

    matches = list(SECTION_PATTERN.finditer(text))

    if not matches:
        return [
            {
                "heading": "General Content",
                "clause_number": "",
                "text": text.strip()
            }
        ]

    sections = []

    # Preserve any text appearing before the first heading.
    preamble = text[:matches[0].start()].strip()

    if preamble:
        sections.append({
            "heading": "General Content",
            "clause_number": "",
            "text": preamble
        })

    for index, match in enumerate(matches):

        start = match.start()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(text)

        section_text = text[start:end].strip()

        heading = match.group("title").strip()
        clause_number = match.group("number").rstrip(".")

        if section_text:
            sections.append({
                "heading": heading,
                "clause_number": clause_number,
                "text": section_text
            })

    return sections


def split_long_section(
    text: str,
    chunk_size: int,
    chunk_overlap: int
) -> list[str]:
    """
    Split lengthy sections into smaller overlapping chunks.
    """

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        if end < text_length:

            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end >= text_length:
            break

        start = max(start + 1, end - chunk_overlap)

    return chunks


def create_chunks(
    records: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[dict[str, Any]]:
    """
    Create clause-aware chunks from processed contract records.

    Long clauses are further divided using character-based chunking.

    Each chunk retains its document and clause metadata.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    chunks = []
    global_chunk_id = 0

    for record in records:

        text = record["text"].strip()

        if not text:
            continue

        # Identify contract sections.
        sections = split_into_sections(text)

        for section in sections:

            section_text = section["text"]

            # Keep short clauses intact.
            if len(section_text) <= chunk_size:
                section_chunks = [section_text]

            else:
                section_chunks = split_long_section(
                    section_text,
                    chunk_size,
                    chunk_overlap
                )

            for chunk_text in section_chunks:

                chunk = {
                    "chunk_id": global_chunk_id,
                    "text": chunk_text,
                    "source": record["source"],
                    "file_type": record["file_type"],
                    "character_count": len(chunk_text),
                    "section_heading": section["heading"],
                    "clause_number": section["clause_number"]
                }

                # Preserve original document metadata.
                if "page" in record:
                    chunk["page"] = record["page"]

                if "paragraph" in record:
                    chunk["paragraph"] = record["paragraph"]

                chunks.append(chunk)

                global_chunk_id += 1

    return chunks


if __name__ == "__main__":

    sample_records = [
        {
            "text": """
SERVICE AGREEMENT

1. PARTIES
This agreement is between ABC Technologies Pvt. Ltd.
and XYZ Solutions Pvt. Ltd.

2. SERVICES
XYZ Solutions agrees to provide software development
and technical support services.

3. PAYMENT TERMS
ABC Technologies shall pay ₹50,000 per month.
Payments must be completed within 30 days of receiving an invoice.

4. CONFIDENTIALITY
Both parties agree to protect confidential business information
and shall not disclose it to unauthorized third parties.

5. TERMINATION
Either party may terminate this agreement by providing
30 days' written notice.

6. GOVERNING LAW
This agreement shall be governed by the laws of India.
""",
            "source": "sample_contract.pdf",
            "file_type": "pdf",
            "page": 1
        }
    ]

    chunks = create_chunks(
        sample_records,
        chunk_size=1000,
        chunk_overlap=200
    )

    print(f"\nTotal chunks created: {len(chunks)}")

    for chunk in chunks:

        print("\n" + "=" * 60)

        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Clause Number: {chunk['clause_number']}")
        print(f"Section: {chunk['section_heading']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk.get('page')}")
        print(f"Characters: {chunk['character_count']}")
        print(f"Text:\n{chunk['text']}")