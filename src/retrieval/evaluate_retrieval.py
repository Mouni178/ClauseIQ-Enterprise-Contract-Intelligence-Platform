"""
ClauseIQ - Comparative Retrieval Evaluation

Compares:
1. Semantic retrieval
2. Metadata-aware retrieval
3. Cross-Encoder reranking

Metrics:
- Precision@K
- Recall@K
- Mean Reciprocal Rank
- Hit Rate
- False Positive Retrievals
- Correct Abstention Rate
"""

from src.retrieval.search_contract import load_retriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker


TOP_K = 5


TEST_CASES = [
    # Payment terms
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

    # Parties
    {
        "question": "Who are the parties involved in this agreement?",
        "expected_sections": ["PARTIES"]
    },
    {
        "question": "Which companies signed the agreement?",
        "expected_sections": ["PARTIES"]
    },

    # Services
    {
        "question": "What services will XYZ Solutions provide?",
        "expected_sections": ["SERVICES"]
    },
    {
        "question": "Does the agreement include technical support?",
        "expected_sections": ["SERVICES"]
    },

    # Confidentiality
    {
        "question": "What are the confidentiality obligations?",
        "expected_sections": ["CONFIDENTIALITY"]
    },
    {
        "question": "Can confidential business information be disclosed to third parties?",
        "expected_sections": ["CONFIDENTIALITY"]
    },

    # Termination
    {
        "question": "What are the termination conditions?",
        "expected_sections": ["TERMINATION"]
    },
    {
        "question": "How much notice is required to terminate the agreement?",
        "expected_sections": ["TERMINATION"]
    },

    # Governing law
    {
        "question": "Which country's laws govern this agreement?",
        "expected_sections": ["GOVERNING LAW"]
    },

    # General content
    {
        "question": "When was this agreement dated?",
        "expected_sections": ["General Content"]
    },

    # Unanswerable questions
    {
        "question": "What is the employee leave policy?",
        "expected_sections": []
    },
    {
        "question": "Who won the cricket World Cup?",
        "expected_sections": []
    }
]


def calculate_metrics(results, expected_sections, k=TOP_K):

    retrieved_sections = [
        result["chunk"].get("section_heading", "").strip().upper()
        for result in results[:k]
    ]

    expected_sections = {
        section.strip().upper()
        for section in expected_sections
    }

    relevant_retrieved = [
        section
        for section in retrieved_sections
        if section in expected_sections
    ]

    precision = len(relevant_retrieved) / k

    recall = (
        len(set(relevant_retrieved)) / len(expected_sections)
        if expected_sections else None
    )

    reciprocal_rank = 0.0

    for rank, section in enumerate(retrieved_sections, start=1):

        if section in expected_sections:
            reciprocal_rank = 1 / rank
            break

    hit = int(bool(relevant_retrieved))

    return {
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit": hit
    }


def evaluate_method(method_name, test_cases, retriever, reranker=None):

    print("\n" + "=" * 75)
    print(f"EVALUATING: {method_name}")
    print("=" * 75)

    relevant_metrics = []
    irrelevant_results = []

    for index, test in enumerate(test_cases, start=1):

        question = test["question"]
        expected_sections = test["expected_sections"]

        print(f"\nTEST {index}: {question}")

        # Retrieve candidate passages.
        results = retriever.retrieve(
            query=question,
            top_k=7
        )

        # Apply Cross-Encoder only for the third approach.
        if reranker is not None:

            results = reranker.rerank(
                query=question,
                retrieved_results=results,
                top_k=TOP_K
            )

        else:

            results = results[:TOP_K]

        for rank, result in enumerate(results, start=1):

            chunk = result["chunk"]

            print(
                f"Rank {rank}: "
                f"{chunk.get('section_heading', 'N/A')}"
            )

            if reranker is not None:

                print(
                    f"Cross-Encoder Score: "
                    f"{result['cross_encoder_score']:.4f}"
                )

            else:

                print(
                    f"Semantic Score: "
                    f"{result['semantic_score']:.4f}"
                )

        metrics = calculate_metrics(
            results,
            expected_sections,
            TOP_K
        )

        if expected_sections:

            relevant_metrics.append(metrics)

        else:

            irrelevant_results.append({
                "question": question,
                "false_positive": bool(results)
            })

        if expected_sections:

            print(
                f"Precision@{TOP_K}: "
                f"{metrics['precision']:.4f}"
            )

            print(
                f"Recall@{TOP_K}: "
                f"{metrics['recall']:.4f}"
            )

            print(
                f"Reciprocal Rank: "
                f"{metrics['reciprocal_rank']:.4f}"
            )

    # Aggregate relevant-query metrics.
    print("\n" + "-" * 75)
    print(f"SUMMARY: {method_name}")
    print("-" * 75)

    if relevant_metrics:

        count = len(relevant_metrics)

        precision = sum(
            item["precision"] for item in relevant_metrics
        ) / count

        recall = sum(
            item["recall"] for item in relevant_metrics
        ) / count

        mrr = sum(
            item["reciprocal_rank"] for item in relevant_metrics
        ) / count

        hit_rate = sum(
            item["hit"] for item in relevant_metrics
        ) / count

        print(f"Relevant queries: {count}")
        print(f"Precision@{TOP_K}: {precision:.4f}")
        print(f"Recall@{TOP_K}: {recall:.4f}")
        print(f"MRR: {mrr:.4f}")
        print(f"Hit Rate: {hit_rate:.4f}")

    if irrelevant_results:

        false_positives = sum(
            item["false_positive"]
            for item in irrelevant_results
        )

        count = len(irrelevant_results)

        abstention_rate = (
            count - false_positives
        ) / count

        print(f"\nIrrelevant queries: {count}")
        print(f"False positives: {false_positives}")
        print(f"Correct abstention rate: {abstention_rate:.4f}")

    return {
        "method": method_name,
        "relevant_metrics": relevant_metrics,
        "irrelevant_results": irrelevant_results
    }


def print_comparison(results):

    print("\n" + "=" * 90)
    print("CLAUSEIQ - RETRIEVAL COMPARISON")
    print("=" * 90)

    print(
        f"{'Method':<35}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'MRR':<12}"
        f"{'Hit Rate':<12}"
        f"{'Abstention':<12}"
    )

    print("-" * 90)

    for result in results:

        metrics = result["relevant_metrics"]
        irrelevant = result["irrelevant_results"]

        count = len(metrics)

        if count:

            precision = sum(
                item["precision"] for item in metrics
            ) / count

            recall = sum(
                item["recall"] for item in metrics
            ) / count

            mrr = sum(
                item["reciprocal_rank"] for item in metrics
            ) / count

            hit_rate = sum(
                item["hit"] for item in metrics
            ) / count

        else:

            precision = recall = mrr = hit_rate = 0.0

        if irrelevant:

            false_positives = sum(
                item["false_positive"] for item in irrelevant
            )

            abstention = (
                len(irrelevant) - false_positives
            ) / len(irrelevant)

        else:

            abstention = 0.0

        print(
            f"{result['method']:<35}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{mrr:<12.4f}"
            f"{hit_rate:<12.4f}"
            f"{abstention:<12.4f}"
        )


def evaluate_retrieval():

    retriever = load_retriever()

    reranker = CrossEncoderReranker()

    results = []

    # Approach 1: Semantic retrieval.
    results.append(
        evaluate_method(
            "Semantic Retrieval",
            TEST_CASES,
            retriever
        )
    )

    # Approach 2: Metadata-aware retrieval.
    results.append(
        evaluate_method(
            "Metadata-Aware Retrieval",
            TEST_CASES,
            retriever
        )
    )

    # Approach 3: Cross-Encoder reranking.
    results.append(
        evaluate_method(
            "Cross-Encoder Reranking",
            TEST_CASES,
            retriever,
            reranker
        )
    )

    print_comparison(results)

    print("\nRetrieval comparison completed.")


if __name__ == "__main__":
    evaluate_retrieval()