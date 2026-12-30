
from pathlib import Path

import pytest

from src.ingestion.process_document import process_document


def test_process_document():
    files = list(Path("data/raw").glob("*.pdf"))
    files += list(Path("data/raw").glob("*.docx"))

    if not files:
        pytest.skip("No sample contract available in data/raw")

    records = process_document(str(files[0]))

    assert len(records) > 0

    for record in records:
        assert record["text"]
        assert record["source"] == files[0].name
        assert record["character_count"] > 0


def test_missing_document():
    with pytest.raises(FileNotFoundError):
        process_document("data/raw/nonexistent.pdf")
