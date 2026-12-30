
from src.retrieval.search_contract import load_retriever


TEST_QUERIES = [
    {
        "question": "What is the payment deadline?",
        "expected": "relevant"
    },
    {
        "question": "What are the payment terms?",
        "expected": "relevant"
    },
    {
        "question": "What are the termination conditions?",
        "expected": "relevant"
    },
    {
        "question": "What are the confidentiality obligations?",
        "expected": "relevant"
    },
    {
        "question": "What is the employee leave policy?",
        "expected": "irrelevant"
    },
    {
        "question": "Who won the cricket World Cup?",
        "expected": "irrelevant"
    }
]


def evaluate_retrieval():

    retriever = load_retriever()

    print("\n" + "=" * 65)
    print("CLAUSEIQ - RETRIEVAL RELEVANCE EVALUATION")
    print("=" * 65)

    for index, test in enumerate(TEST_QUERIES, start=1):

        question = test["question"]
        expected = test["expected"]

        results = retriever.retrieve(
            query=question,
            top_k=3
        )

        print(f"\nTest {index}")
        print("-" * 65)
        print(f"Question: {question}")
        print(f"Expected: {expected}")

        if not results:
            print("No results retrieved.")
            continue

        for rank, result in enumerate(results, start=1):

            chunk = result["chunk"]

            print(f"\nResult {rank}")
            print(f"Similarity Score: {result['score']:.4f}")
            print(f"Document: {chunk.get('source')}")
            print(f"Retrieved Text: {chunk.get('text', '')[:300]}")

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    evaluate_retrieval()
