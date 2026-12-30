
from typing import Any

from src.embeddings.embedding_model import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore


class ContractRetriever:
    """
    Retrieve relevant contract chunks using semantic similarity.
    """

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        vector_store: FAISSVectorStore
    ):
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict[str, Any]]:
        """
        Convert a user question into an embedding
        and retrieve the most relevant contract chunks.
        """

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Convert the question into an embedding.
        query_chunks = [
            {
                "chunk_id": -1,
                "text": query
            }
        ]

        query_embedding = (
            self.embedding_generator.generate_embeddings(
                query_chunks
            )
        )

        # Retrieve relevant chunks from FAISS.
        results = self.vector_store.search(
            query_embedding[0],
            top_k=top_k
        )

        return results


if __name__ == "__main__":

    from src.embeddings.embedding_model import EmbeddingGenerator

    print("Loading embedding model...")

    embedding_generator = EmbeddingGenerator()

    print("Loading FAISS database...")

    vector_store = FAISSVectorStore.load("artifacts/vectorstore")

    retriever = ContractRetriever(
        embedding_generator=embedding_generator,
        vector_store=vector_store
    )

    question = "What is the payment deadline?"

    results = retriever.retrieve(
        query=question,
        top_k=3
    )

    print("\nRETRIEVAL RESULTS")
    print("=" * 60)

    for result in results:

        chunk = result["chunk"]

        print(f"\nSimilarity Score: {result['score']:.4f}")
        print(f"Source: {chunk['source']}")

        if "page" in chunk:
            print(f"Page: {chunk['page']}")

        if "paragraph" in chunk:
            print(f"Paragraph: {chunk['paragraph']}")

        print(f"Retrieved Text: {chunk['text']}")
        print("-" * 60)
