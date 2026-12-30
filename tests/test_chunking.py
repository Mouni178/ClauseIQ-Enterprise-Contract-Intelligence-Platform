
import pytest

from src.preprocessing.chunking import create_chunks


def sample_records():
    return [
        {
            "text": "A " * 1500,
            "source": "contract.pdf",
            "file_type": "pdf",
            "page": 1
        }
    ]


def test_chunks_are_created():
    chunks = create_chunks(sample_records())

    assert len(chunks) > 1


def test_chunk_size():
    chunks = create_chunks(
        sample_records(),
        chunk_size=100,
        chunk_overlap=20
    )

    assert all(
        len(chunk["text"]) <= 100
        for chunk in chunks
    )


def test_metadata_preserved():
    chunks = create_chunks(sample_records())

    assert chunks[0]["source"] == "contract.pdf"
    assert chunks[0]["page"] == 1


def test_chunk_ids_are_unique():
    chunks = create_chunks(sample_records())

    ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(ids) == len(set(ids))


def test_empty_text():
    records = [
        {
            "text": "   ",
            "source": "empty.pdf",
            "file_type": "pdf",
            "page": 1
        }
    ]

    assert create_chunks(records) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        create_chunks(sample_records(), chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        create_chunks(
            sample_records(),
            chunk_size=100,
            chunk_overlap=100
        )