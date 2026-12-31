from unittest.mock import Mock

import pytest

from src.retrieval.advanced_retriever import AdvancedContractRetriever


@pytest.fixture
def mock_components():

    base_retriever = Mock()
    reranker = Mock()

    return base_retriever, reranker


def test_retrieve_returns_reranked_results(mock_components):

    base_retriever, reranker = mock_components

    candidates = [
        {
            "score": 0.8,
            "semantic_score": 0.8,
            "chunk": {
                "text": "Payment must be completed within 30 days.",
                "section_heading": "PAYMENT TERMS"
            }
        }
    ]

    reranked = [
        {
            **candidates[0],
            "cross_encoder_score": 5.5
        }
    ]

    base_retriever.retrieve.return_value = candidates
    reranker.rerank.return_value = reranked

    advanced = AdvancedContractRetriever(
        base_retriever,
        reranker,
        relevance_threshold=-5.0
    )

    results = advanced.retrieve("What is the payment deadline?")

    assert len(results) == 1
    assert results[0]["cross_encoder_score"] == 5.5


def test_retrieve_filters_low_scores(mock_components):

    base_retriever, reranker = mock_components

    base_retriever.retrieve.return_value = [
        {"score": 0.8, "chunk": {"text": "Test"}}
    ]

    reranker.rerank.return_value = [
        {
            "score": 0.8,
            "chunk": {"text": "Test"},
            "cross_encoder_score": -8.0
        }
    ]

    advanced = AdvancedContractRetriever(
        base_retriever,
        reranker,
        relevance_threshold=-5.0
    )

    results = advanced.retrieve("What is the payment deadline?")

    assert results == []


def test_retrieve_returns_empty_when_no_candidates(mock_components):

    base_retriever, reranker = mock_components

    base_retriever.retrieve.return_value = []

    advanced = AdvancedContractRetriever(
        base_retriever,
        reranker,
        relevance_threshold=-5.0
    )

    results = advanced.retrieve("What is the payment deadline?")

    assert results == []
    reranker.rerank.assert_not_called()


def test_retrieve_passes_top_k_to_components(mock_components):

    base_retriever, reranker = mock_components

    base_retriever.retrieve.return_value = [
        {"score": 0.8, "chunk": {"text": "Test"}}
    ]

    reranker.rerank.return_value = [
        {
            "score": 0.8,
            "chunk": {"text": "Test"},
            "cross_encoder_score": 5.0
        }
    ]

    advanced = AdvancedContractRetriever(
        base_retriever,
        reranker,
        relevance_threshold=-5.0
    )

    advanced.retrieve(
        "What is the payment deadline?",
        top_k=3
    )

    base_retriever.retrieve.assert_called_once_with(
        query="What is the payment deadline?",
        top_k=7
    )

    reranker.rerank.assert_called_once_with(
        query="What is the payment deadline?",
        retrieved_results=base_retriever.retrieve.return_value,
        top_k=3
    )