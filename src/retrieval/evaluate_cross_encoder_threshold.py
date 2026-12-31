from src.retrieval.search_contract import load_retriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker


TEST_CASES = [
    {
        "question": "What is the payment deadline?",
        "expected_answerable": True
    },
    {
        "question": "How much must ABC Technologies pay monthly?",
        "expected_answerable": True
    },
    {
        "question": "What are the payment terms?",
        "expected_answerable": True
    },
    {
        "question": "Who are the parties involved in this agreement?",
        "expected_answerable": True
    },
    {
        "question": "Which companies signed the agreement?",
        "expected_answerable": True
    },
    {
        "question": "What services will XYZ Solutions provide?",
        "expected_answerable": True
    },
    {
        "question": "Does the agreement include technical support?",
        "expected_answerable": True
    },
    {
        "question": "What are the confidentiality obligations?",
        "expected_answerable": True
    },
    {
        "question": "Can confidential business information be disclosed to third parties?",
        "expected_answerable": True
    },
    {
        "question": "What are the termination conditions?",
        "expected_answerable": True
    },
    {
        "question": "How much notice is required to terminate the agreement?",
        "expected_answerable": True
    },
    {
        "question": "Which country's laws govern this agreement?",
        "expected_answerable": True
    },
    {
        "question": "When was this agreement dated?",
        "expected_answerable": True
    },
    {
        "question": "What is the employee leave policy?",
        "expected_answerable": False
    },
    {
        "question": "Who won the cricket World Cup?",
        "expected_answerable": False
    }
]


THRESHOLDS = [-5.0, -3.0, -2.0, 0.0, 2.0]


def calculate_metrics(actual, predicted):

    tp = sum(
        a and p for a, p in zip(actual, predicted)
    )

    tn = sum(
        not a and not p for a, p in zip(actual, predicted)
    )

    fp = sum(
        not a and p for a, p in zip(actual, predicted)
    )

    fn = sum(
        a and not p for a, p in zip(actual, predicted)
    )

    accuracy = (tp + tn) / len(actual)

    precision = tp / (tp + fp) if (tp + fp) else 0

    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0
    )

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


def main():

    retriever = load_retriever()
    reranker = CrossEncoderReranker()

    question_scores = []

    print("\n" + "=" * 85)
    print("CLAUSEIQ - CROSS-ENCODER THRESHOLD EVALUATION")
    print("=" * 85)

    for test in TEST_CASES:

        question = test["question"]
        expected = test["expected_answerable"]

        results = retriever.retrieve(
            query=question,
            top_k=7
        )

        if not results:
            highest_score = None
        else:
            reranked = reranker.rerank(
                query=question,
                retrieved_results=results,
                top_k=7
            )

            highest_score = reranked[0]["cross_encoder_score"]

        question_scores.append({
            "question": question,
            "actual": expected,
            "score": highest_score
        })

        print(f"\nQuestion: {question}")
        print(f"Expected answerable: {expected}")
        print(f"Highest Cross-Encoder score: {highest_score}")


    print("\n" + "=" * 85)
    print("THRESHOLD COMPARISON")
    print("=" * 85)

    actual = [
        item["actual"]
        for item in question_scores
    ]

    for threshold in THRESHOLDS:

        predicted = [
            item["score"] is not None
            and item["score"] >= threshold
            for item in question_scores
        ]

        metrics = calculate_metrics(actual, predicted)

        print(f"\nThreshold: {threshold}")

        for name, value in metrics.items():

            if name in ["Accuracy", "Precision", "Recall", "F1"]:
                print(f"{name}: {value:.4f}")
            else:
                print(f"{name}: {value}")


if __name__ == "__main__":
    main()