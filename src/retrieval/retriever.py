import re


class ContractRetriever:
    """
    Retrieve contract chunks using semantic similarity
    and metadata-aware ranking.
    """

    def __init__(
        self,
        embedding_generator,
        vector_store,
        relevance_threshold=0.20,
        heading_boost=0.08
    ):
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
        self.relevance_threshold = relevance_threshold
        self.heading_boost = heading_boost

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Convert text into lowercase keyword tokens."""

        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def _calculate_heading_bonus(
        self,
        query: str,
        chunk: dict
    ) -> float:
        """Calculate additional ranking score from heading matches."""

        query_words = self._tokenize(query)

        heading = chunk.get("section_heading", "")
        heading_words = self._tokenize(heading)

        stop_words = {
            "what", "are", "the", "is", "a", "an",
            "of", "in", "on", "for", "to", "and",
            "how", "does", "do", "this", "that"
        }

        query_words -= stop_words

        if not heading_words:
            return 0.0

        matching_words = query_words.intersection(heading_words)

        if matching_words:
            return self.heading_boost

        return 0.0

    def retrieve(self, query: str, top_k: int = 5):
        """Retrieve and rerank relevant contract chunks."""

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

        query = query.strip()

        # Generate query embedding.
        query_data = [{"text": query}]

        query_embedding = self.embedding_generator.generate_embeddings(
            query_data
        )

        # Retrieve candidate contract chunks.
        results = self.vector_store.search(
            query_embedding[0],
            top_k=top_k
        )

        relevant_results = []

        for result in results:

            semantic_score = float(result["score"])

            # Apply semantic relevance threshold.
            if semantic_score < self.relevance_threshold:
                continue

            chunk = result["chunk"]

            # Calculate heading relevance bonus.
            heading_bonus = self._calculate_heading_bonus(
                query,
                chunk
            )

            ranking_score = semantic_score + heading_bonus

            relevant_results.append({
                **result,
                "semantic_score": semantic_score,
                "heading_bonus": heading_bonus,
                "ranking_score": ranking_score
            })

        # Sort by final ranking score.
        relevant_results.sort(
            key=lambda item: item["ranking_score"],
            reverse=True
        )

        return relevant_results