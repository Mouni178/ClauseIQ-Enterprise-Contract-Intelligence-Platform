from src.retrieval.search_contract import load_retriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker


TEST_CASES = [
    {
        "question": "What is the payment deadline?",
        "expected_sections": ["PAYMENT TERMS"]
    },
    {
        "question": "How much must ABC Technologies pay monthly?",
        "expected_sections": ["PAYMENT TERMS"]
    },
    {
        "question": "What are the payment terms?",
        "expected_sections": ["PAYMENT TERMS"]
    },
    {
        "question": "Who are the parties involved in this agreement?",
        "expected_sections": ["PARTIES"]
    },
    {
        "question": "Which companies signed the agreement?",
        "expected_sections": ["PARTIES"]
    },
    {
        "question": "What services will XYZ Solutions provide?",
        "expected_sections": ["SERVICES"]
    },
    {
        "question": "Does the agreement include technical support?",
        "expected_sections": ["SERVICES"]
    },
    {
        "question": "What are the confidentiality obligations?",
        "expected_sections": ["CONFIDENTIALITY"]
    },
    {
        "question": "Can confidential business information be disclosed to third parties?",
        "expected_sections": ["CONFIDENTIALITY"]
    },
    {
        "question": "What are the termination conditions?",
        "expected_sections": ["TERMINATION"]
    },
    {
        "question": "How much notice is required to terminate the agreement?",
        "expected_sections": ["TERMINATION"]
    },
    {
        "question": "Which country's laws govern this agreement?",
        "expected_sections": ["GOVERNING LAW"]
    },
    {
        "question": "When was this agreement dated?",
        "expected_sections": ["General Content"]
    },
    {
        "question": "What is the employee leave policy?",
        "expected_sections": []
    },
    {
        "question": "Who won the cricket World Cup?",
        "expected_sections": []
    }
]


def main():

    retriever = load_retriever()
    reranker = CrossEncoderReranker()

    relevant_scores = []
    irrelevant_scores = []

    print("\n" + "=" * 85)
    print("CLAUSEIQ - CROSS-ENCODER THRESHOLD EXPERIMENT")
    print("=" * 85)

    for index, test in enumerate(TEST_CASES, start=1):

        question = test["question"]
        expected_sections = test["expected_sections"]

        print("\n" + "-" * 85)
        print(f"TEST {index}: {question}")

        results = retriever.retrieve(
            query=question,
            top_k=7
        )

        if not results:
            print("No candidate passages retrieved.")
            continue

        reranked_results = reranker.rerank(
            query=question,
            retrieved_results=results,
            top_k=7
        )

        if not expected_sections:
            print("Expected: UNANSWERABLE")
        else:
            print(f"Expected sections: {expected_sections}")

        for rank, result in enumerate(reranked_results, start=1):

            chunk = result["chunk"]
            section = chunk.get("section_heading", "Unknown")
            score = result["cross_encoder_score"]

            is_relevant = section in expected_sections

            if is_relevant:
                relevant_scores.append(score)
                label = "RELEVANT"
            else:
                irrelevant_scores.append(score)
                label = "IRRELEVANT"

            print(
                f"Rank {rank} | "
                f"Section: {section} | "
                f"Score: {score:.4f} | "
                f"{label}"
            )

    print("\n" + "=" * 85)
    print("SCORE ANALYSIS")
    print("=" * 85)

    if relevant_scores:
        print("\nRelevant passages:")
        print(f"Count: {len(relevant_scores)}")
        print(f"Minimum score: {min(relevant_scores):.4f}")
        print(f"Maximum score: {max(relevant_scores):.4f}")
        print(
            f"Average score: "
            f"{sum(relevant_scores) / len(relevant_scores):.4f}"
        )

    if irrelevant_scores:
        print("\nIrrelevant passages:")
        print(f"Count: {len(irrelevant_scores)}")
        print(f"Minimum score: {min(irrelevant_scores):.4f}")
        print(f"Maximum score: {max(irrelevant_scores):.4f}")
        print(
            f"Average score: "
            f"{sum(irrelevant_scores) / len(irrelevant_scores):.4f}"
        )

    print("\nThreshold experiment completed.")


if __name__ == "__main__":
    main()