class ContractRetriever:
    """
    Retrieve relevant contract chunks using semantic similarity.
    """

    def __init__(
        self,
        embedding_generator,
        vector_store,
        relevance_threshold=0.20
    ):
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
        self.relevance_threshold = relevance_threshold

    def retrieve(self, query: str, top_k: int = 5):

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        # Convert query into the dictionary format expected
        # by EmbeddingGenerator.
        query_data = [{"text": query.strip()}]

        query_embedding = self.embedding_generator.generate_embeddings(
            query_data
        )

        # Retrieve similar contract chunks.
        results = self.vector_store.search(
            query_embedding[0],
            top_k=top_k
        )

        # Filter results using the relevance threshold.
        relevant_results = [
            result
            for result in results
            if result["score"] >= self.relevance_threshold
        ]

        return relevant_results