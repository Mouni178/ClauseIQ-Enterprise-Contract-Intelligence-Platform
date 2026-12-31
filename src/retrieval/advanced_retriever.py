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
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.relevance_threshold = relevance_threshold

    def retrieve(self, query: str, top_k: int = 5):

        candidates = self.base_retriever.retrieve(
            query=query,
            top_k=max(top_k, 7)
        )

        if not candidates:
            return []

        reranked_results = self.reranker.rerank(
            query=query,
            retrieved_results=candidates,
            top_k=top_k
        )

        filtered_results = [
            result
            for result in reranked_results
            if result["cross_encoder_score"] >= self.relevance_threshold
        ]

        return filtered_results