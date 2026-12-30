
import numpy as np
import pytest

from src.retrieval.retriever import ContractRetriever


class MockEmbeddingGenerator:

    def generate_embeddings(self, chunks):

        return np.array(
            [[0.9, 0.1, 0.2]],
            dtype=np.float32
        )


class MockVectorStore:

    def search(self, query_embedding, top_k=5):

        return [
            {
                "score": 0.95,
                "chunk": {
                    "chunk_id": 0,
                    "text": "Payments must be completed within 30 days.",
                    "source": "contract.pdf",
                    "page": 1
                }
            }
        ][:top_k]


def create_retriever():

    embedding_generator = MockEmbeddingGenerator()
    vector_store = MockVectorStore()

    return ContractRetriever(
        embedding_generator,
        vector_store
    )


def test_retrieve_results():

    retriever = create_retriever()

    results = retriever.retrieve(
        "What is the payment deadline?"
    )

    assert len(results) == 1

    assert (
        results[0]["chunk"]["source"]
        == "contract.pdf"
    )


def test_retrieve_preserves_page_number():

    retriever = create_retriever()

    results = retriever.retrieve(
        "Where is the payment clause?"
    )

    assert results[0]["chunk"]["page"] == 1


def test_empty_query():

    retriever = create_retriever()

    with pytest.raises(ValueError):

        retriever.retrieve(" ")


def test_invalid_top_k():

    retriever = create_retriever()

    with pytest.raises(ValueError):

        retriever.retrieve(
            "Payment deadline?",
            top_k=0
        )


def test_invalid_query_type():

    retriever = create_retriever()

    with pytest.raises(TypeError):

        retriever.retrieve(123)
