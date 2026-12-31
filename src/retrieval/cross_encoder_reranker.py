from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """
    Rerank retrieved contract passages using a Cross-Encoder.

    The model evaluates the question and each passage together
    to estimate their relevance.
    """

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        print(f"Loading Cross-Encoder: {model_name}")

        self.model = CrossEncoder(model_name)

        print("Cross-Encoder loaded successfully.")

    def rerank(
        self,
        query: str,
        retrieved_results: list,
        top_k: int = 5
    ):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if not retrieved_results:
            return []

        # Prepare question-passage pairs.
        pairs = [
            [
                query,
                result["chunk"]["text"]
            ]
            for result in retrieved_results
        ]

        # Calculate cross-encoder relevance scores.
        scores = self.model.predict(pairs)

        reranked_results = []

        for result, score in zip(retrieved_results, scores):

            reranked_results.append({
                **result,
                "cross_encoder_score": float(score)
            })

        # Sort using cross-encoder scores.
        reranked_results.sort(
            key=lambda item: item["cross_encoder_score"],
            reverse=True
        )

        return reranked_results[:top_k]