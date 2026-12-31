from src.retrieval.search_contract import load_retriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker


def main():

    retriever = load_retriever()
    reranker = CrossEncoderReranker()

    test_questions = [
        "What is the payment deadline?",
        "What are the termination conditions?",
        "What are the confidentiality obligations?",
        "What is the employee leave policy?",
        "Who won the cricket World Cup?"
    ]

    for question in test_questions:

        print("\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print("=" * 70)

        # Retrieve candidates using the existing retriever.
        results = retriever.retrieve(
            query=question,
            top_k=7
        )

        if not results:
            print("No candidate passages retrieved.")
            continue

        # Rerank candidates using the Cross-Encoder.
        reranked_results = reranker.rerank(
            query=question,
            retrieved_results=results,
            top_k=5
        )

        print("\nCROSS-ENCODER RANKING")

        for rank, result in enumerate(reranked_results, start=1):

            chunk = result["chunk"]

            print(f"\nRank: {rank}")
            print(f"Section: {chunk.get('section_heading')}")
            print(
                f"Semantic Score: "
                f"{result['semantic_score']:.4f}"
            )
            print(
                f"Cross-Encoder Score: "
                f"{result['cross_encoder_score']:.4f}"
            )
            print(f"Text: {chunk['text']}")


if __name__ == "__main__":
    main()