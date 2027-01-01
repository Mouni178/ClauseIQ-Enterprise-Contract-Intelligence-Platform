from unittest.mock import Mock

import pytest

from src.retrieval.advanced_retriever import AdvancedContractRetriever


@pytest.fixture
def mock_components():
    """Create mock base retriever and cross-encoder reranker."""
    base_retriever = Mock()
    reranker = Mock()

    return base_retriever, reranker


def create_advanced_retriever(mock_components, threshold=-5.0):
    """Create an AdvancedContractRetriever using mock components."""
    base_retriever, reranker = mock_components

    return AdvancedContractRetriever(
        base_retriever=base_retriever,
        reranker=reranker,
        relevance_threshold=threshold
    )


def test_retrieve_returns_reranked_results(mock_components):
    base_retriever, reranker = mock_components

    candidates = [
        {
            "chunk": {"text": "Payment must be completed within 30 days."},
            "score": 0.85
        }
    ]

    reranked_results = [
        {
            **candidates[0],
            "cross_encoder_score": 2.5
        }
    ]

    base_retriever.retrieve.return_value = candidates
    reranker.rerank.return_value = reranked_results

    retriever = create_advanced_retriever(mock_components)

    results = retriever.retrieve("What is the payment deadline?")

    assert len(results) == 1
    assert results[0]["cross_encoder_score"] == 2.5

    base_retriever.retrieve.assert_called_once()
    reranker.rerank.assert_called_once()


def test_retrieve_filters_low_scores(mock_components):
    base_retriever, reranker = mock_components

    candidates = [
        {
            "chunk": {"text": "Payment terms"},
            "score": 0.85
        }
    ]

    reranked_results = [
        {
            **candidates[0],
            "cross_encoder_score": -8.0
        }
    ]

    base_retriever.retrieve.return_value = candidates
    reranker.rerank.return_value = reranked_results

    retriever = create_advanced_retriever(
        mock_components,
        threshold=-5.0
    )

    results = retriever.retrieve("What are the payment terms?")

    assert results == []


def test_retrieve_returns_empty_when_no_candidates(mock_components):
    base_retriever, reranker = mock_components

    base_retriever.retrieve.return_value = []

    retriever = create_advanced_retriever(mock_components)

    results = retriever.retrieve("What is the payment deadline?")

    assert results == []

    reranker.rerank.assert_not_called()


def test_retrieve_passes_top_k_to_components(mock_components):
    base_retriever, reranker = mock_components

    candidates = [
        {
            "chunk": {"text": "Payment terms"},
            "score": 0.85
        }
    ]

    reranked_results = [
        {
            **candidates[0],
            "cross_encoder_score": 2.5
        }
    ]

    base_retriever.retrieve.return_value = candidates
    reranker.rerank.return_value = reranked_results

    retriever = create_advanced_retriever(mock_components)

    retriever.retrieve(
        query="What are the payment terms?",
        top_k=3
    )

    base_retriever.retrieve.assert_called_once_with(
        query="What are the payment terms?",
        top_k=7
    )

    reranker.rerank.assert_called_once_with(
        query="What are the payment terms?",
        retrieved_results=candidates,
        top_k=3
    )


def test_retrieve_rejects_empty_query(mock_components):
    retriever = create_advanced_retriever(mock_components)

    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_retrieve_rejects_non_string_query(mock_components):
    retriever = create_advanced_retriever(mock_components)

    with pytest.raises(TypeError):
        retriever.retrieve(123)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 2.5, True, "5"]
)
def test_retrieve_rejects_invalid_top_k(mock_components, top_k):
    retriever = create_advanced_retriever(mock_components)

    with pytest.raises(ValueError):
        retriever.retrieve(
            query="What are the payment terms?",
            top_k=top_k
        )


def test_constructor_rejects_invalid_threshold(mock_components):
    base_retriever, reranker = mock_components

    with pytest.raises(ValueError):
        AdvancedContractRetriever(
            base_retriever=base_retriever,
            reranker=reranker,
            relevance_threshold=float("nan")
        )


def test_constructor_rejects_missing_retriever(mock_components):
    _, reranker = mock_components

    with pytest.raises(ValueError):
        AdvancedContractRetriever(
            base_retriever=None,
            reranker=reranker
        )