
import numpy as np
import pytest

from src.vectorstore.faiss_store import FAISSVectorStore


def sample_data():

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.9, 0.1, 0.0]
        ],
        dtype=np.float32
    )

    chunks = [
        {
            "chunk_id": 0,
            "text": "Payment within 30 days.",
            "source": "contract.pdf",
            "page": 1
        },
        {
            "chunk_id": 1,
            "text": "Confidentiality agreement.",
            "source": "contract.pdf",
            "page": 2
        },
        {
            "chunk_id": 2,
            "text": "Invoice payment deadline.",
            "source": "contract.pdf",
            "page": 3
        }
    ]

    return embeddings, chunks


def test_add_embeddings():

    embeddings, chunks = sample_data()

    store = FAISSVectorStore(dimension=3)

    store.add_embeddings(embeddings, chunks)

    assert store.index.ntotal == 3
    assert len(store.metadata) == 3


def test_similarity_search():

    embeddings, chunks = sample_data()

    store = FAISSVectorStore(dimension=3)

    store.add_embeddings(embeddings, chunks)

    query = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32
    )

    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0]["chunk"]["chunk_id"] == 0


def test_save_and_load(tmp_path):

    embeddings, chunks = sample_data()

    store = FAISSVectorStore(dimension=3)

    store.add_embeddings(embeddings, chunks)

    store.save(str(tmp_path))

    loaded_store = FAISSVectorStore.load(str(tmp_path))

    assert loaded_store.index.ntotal == 3
    assert len(loaded_store.metadata) == 3


def test_invalid_dimension():

    with pytest.raises(ValueError):

        FAISSVectorStore(dimension=0)


def test_empty_index_search():

    store = FAISSVectorStore(dimension=3)

    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError):

        store.search(query)


def test_invalid_top_k():

    store = FAISSVectorStore(dimension=3)

    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError):

        store.search(query, top_k=0)
