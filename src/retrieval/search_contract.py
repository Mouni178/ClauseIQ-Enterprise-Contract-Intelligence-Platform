
from pathlib import Path

from src.embeddings.embedding_model import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retrieval.retriever import ContractRetriever


VECTORSTORE_DIR = Path("artifacts/vectorstore")


def load_retriever():

    # Step 1: Check whether the FAISS index exists
    index_path = VECTORSTORE_DIR / "contract_index.faiss"
    metadata_path = VECTORSTORE_DIR / "metadata.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "FAISS index or metadata not found. "
            "Run build_index.py first."
        )

    # Step 2: Load the saved FAISS vector store
    vector_store = FAISSVectorStore.load(
        str(VECTORSTORE_DIR)
    )

    # Step 3: Load the embedding model
    embedding_generator = EmbeddingGenerator()

    # Step 4: Create the retriever
    retriever = ContractRetriever(
    embedding_generator=embedding_generator,
    vector_store=vector_store,
    relevance_threshold=0.20
    )

    print("Contract search engine loaded successfully!")

    return retriever


def search_contract():

    retriever = load_retriever()

    print("\n========== CLAUSEIQ CONTRACT SEARCH ==========")

    while True:

        question = input(
            "\nAsk a question about your contract (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("Closing ClauseIQ search engine.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:

            # Retrieve relevant contract passages
            results = retriever.retrieve(
                query=question,
                top_k=5
            )

            if not results:
                print("\nNo relevant contract information found.")
                continue

            print("\n========== SEARCH RESULTS ==========")

            for rank, result in enumerate(results, start=1):

                chunk = result["chunk"]

                print(f"\nResult {rank}")
                print("-" * 45)

                print(f"Similarity Score: {result['score']:.4f}")

                print(f"Document: {chunk.get('source')}")

                print(f"Page: {chunk.get('page', 'Not available')}")

                print(f"Chunk ID: {chunk.get('chunk_id')}")

                print("\nRetrieved Text:")
                print(chunk.get("text", ""))

        except Exception as error:

            print(f"\nSearch failed: {error}")


if __name__ == "__main__":

    search_contract()
