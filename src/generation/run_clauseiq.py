from pathlib import Path

from src.embeddings.embedding_model import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore

from src.retrieval.retriever import ContractRetriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.advanced_retriever import AdvancedContractRetriever

from src.generation.llm import GeminiLLM
from src.generation.rag_pipeline import RAGPipeline


VECTORSTORE_DIR = Path("artifacts/vectorstore")


def load_rag_pipeline():
    """Load all components required for the ClauseIQ RAG pipeline."""

    index_path = VECTORSTORE_DIR / "contract_index.faiss"
    metadata_path = VECTORSTORE_DIR / "metadata.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "FAISS index or metadata not found. "
            "Run the build_index module first."
        )

    print("\nLoading ClauseIQ components...")

    # Load FAISS vector store
    vector_store = FAISSVectorStore.load(str(VECTORSTORE_DIR))
    print("FAISS vector store loaded.")

    # Initialise embedding model
    embedding_generator = EmbeddingGenerator()
    print("Embedding model initialised.")

    # Initialise semantic retriever
    base_retriever = ContractRetriever(
        embedding_generator=embedding_generator,
        vector_store=vector_store
    )
    print("Semantic retriever initialised.")

    # Initialise Cross-Encoder
    reranker = CrossEncoderReranker()
    print("Cross-Encoder reranker initialised.")

    # Initialise advanced retriever
    advanced_retriever = AdvancedContractRetriever(
        base_retriever=base_retriever,
        reranker=reranker,
        relevance_threshold=-5.0
    )
    print("Advanced contract retriever initialised.")

    # Initialise Gemini LLM
    llm = GeminiLLM()
    print("Gemini LLM initialised.")

    # Create RAG pipeline using advanced retrieval
    rag_pipeline = RAGPipeline(
        retriever=advanced_retriever,
        llm=llm
    )

    print("\nClauseIQ Advanced RAG pipeline is ready!")

    return rag_pipeline


def display_answer(result):
    """Display generated answers and source references."""

    print("\n" + "=" * 65)
    print("CLAUSEIQ - CONTRACT INTELLIGENCE")
    print("=" * 65)

    print("\nQUESTION:")
    print(result["question"])

    print("\nGENERATED ANSWER:")
    print("-" * 65)
    print(result["answer"])

    print("\nSOURCE REFERENCES:")
    print("-" * 65)

    sources = result.get("sources", [])

    if not sources:
        print("No source references available.")

    else:
        for index, source in enumerate(sources, start=1):

            print(f"\nSource {index}")

            print(
                f"Document: "
                f"{source.get('file', 'Unknown')}"
            )

            if source.get("page") is not None:
                print(f"Page: {source['page']}")

            if source.get("paragraph") is not None:
                print(f"Paragraph: {source['paragraph']}")

            if source.get("chunk_id") is not None:
                print(f"Chunk ID: {source['chunk_id']}")

            if source.get("similarity_score") is not None:
                print(
                    f"Similarity Score: "
                    f"{source['similarity_score']:.4f}"
                )

    print("\n" + "=" * 65)


def main():

    try:
        rag_pipeline = load_rag_pipeline()

    except Exception as error:
        print(f"\nFailed to initialise ClauseIQ: {error}")
        return

    print("\nAsk questions about your uploaded contracts.")
    print("Type 'exit' to close ClauseIQ.")

    while True:

        question = input("\nYour question: ").strip()

        if question.lower() == "exit":
            print("\nClosing ClauseIQ. Thank you!")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:

            result = rag_pipeline.ask(
                question=question,
                top_k=5
            )

            display_answer(result)

        except Exception as error:
            print(f"\nUnable to generate an answer: {error}")


if __name__ == "__main__":
    main()