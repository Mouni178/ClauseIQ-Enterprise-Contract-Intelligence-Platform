import math

from src.retrieval.retriever import ContractRetriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker


class AdvancedContractRetriever:
    """
    Advanced contract retrieval using semantic search,
    metadata-aware ranking and Cross-Encoder reranking.
    """

    def __init__(
        self,
        base_retriever: ContractRetriever,
        reranker: CrossEncoderReranker,
        relevance_threshold: float = -5.0
    ):

        if base_retriever is None:
            raise ValueError("Base retriever cannot be None.")

        if reranker is None:
            raise ValueError("Reranker cannot be None.")

        if (
            isinstance(relevance_threshold, bool)
            or not isinstance(relevance_threshold, (int, float))
            or not math.isfinite(relevance_threshold)
        ):
            raise ValueError("Relevance threshold must be a finite number.")

        self.base_retriever = base_retriever
        self.reranker = reranker
        self.relevance_threshold = relevance_threshold

    def retrieve(self, query: str, top_k: int = 5):

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        candidates = self.base_retriever.retrieve(
            query=query.strip(),
            top_k=max(top_k, 7)
        )

        if not candidates:
            return []

        reranked_results = self.reranker.rerank(
            query=query.strip(),
            retrieved_results=candidates,
            top_k=top_k
        )

        filtered_results = [
            result
            for result in reranked_results
            if result["cross_encoder_score"] >= self.relevance_threshold
        ]

        return filtered_results