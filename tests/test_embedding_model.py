
import numpy as np
import pytest

from src.embeddings.embedding_model import EmbeddingGenerator


class MockEmbeddingModel:

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    ):
        return np.ones((len(texts), 384), dtype=np.float32)


def test_embedding_generation():
    generator = EmbeddingGenerator.__new__(EmbeddingGenerator)
    generator.model = MockEmbeddingModel()

    chunks = [
        {"chunk_id": 0, "text": "Payment within 30 days."},
        {"chunk_id": 1, "text": "Confidentiality agreement."}
    ]

    embeddings = generator.generate_embeddings(chunks)

    assert embeddings.shape == (2, 384)
    assert embeddings.dtype == np.float32


def test_empty_chunks():
    generator = EmbeddingGenerator.__new__(EmbeddingGenerator)
    generator.model = MockEmbeddingModel()

    with pytest.raises(ValueError):
        generator.generate_embeddings([])


def test_empty_chunk_text():
    generator = EmbeddingGenerator.__new__(EmbeddingGenerator)
    generator.model = MockEmbeddingModel()

    chunks = [
        {"chunk_id": 0, "text": " "}
    ]

    with pytest.raises(ValueError):
        generator.generate_embeddings(chunks)