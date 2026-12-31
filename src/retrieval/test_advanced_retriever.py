from src.retrieval.search_contract import load_retriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.advanced_retriever import AdvancedContractRetriever


def main():

    print("\nLoading ClauseIQ components...")

    base_retriever = load_retriever()
    reranker = CrossEncoderReranker()

    advanced_retriever = AdvancedContractRetriever(
        base_retriever=base_retriever,
        reranker=reranker,
        relevance_threshold=-5.0
    )

    test_questions = [
        "What is the payment deadline?",
        "Who are the parties involved in this agreement?",
        "What services will XYZ Solutions provide?",
        "What are the confidentiality obligations?",
        "What are the termination conditions?",
        "Which country's laws govern this agreement?",
        "What is the employee leave policy?",
        "Who won the cricket World Cup?"
    ]

    print("\n" + "=" * 85)
    print("CLAUSEIQ - ADVANCED RETRIEVAL TEST")
    print("=" * 85)

    for question in test_questions:

        print("\n" + "-" * 85)
        print(f"QUESTION: {question}")

        results = advanced_retriever.retrieve(
            query=question,
            top_k=5
        )

        if not results:
            print("RESULT: No relevant contract evidence found.")
            continue

        print(f"Retrieved passages: {len(results)}")

        for rank, result in enumerate(results, start=1):

            chunk = result["chunk"]

            print(f"\nRank: {rank}")
            print(f"Section: {chunk.get('section_heading')}")
            print(
                f"Semantic score: "
                f"{result.get('semantic_score', result.get('score')):.4f}"
            )
            print(
                f"Cross-Encoder score: "
                f"{result['cross_encoder_score']:.4f}"
            )
            print(f"Text: {chunk['text'][:200]}")


if __name__ == "__main__":
    main()