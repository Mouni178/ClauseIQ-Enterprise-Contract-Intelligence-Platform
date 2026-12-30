from unittest.mock import MagicMock

import pytest

from src.generation.rag_pipeline import RAGPipeline


@pytest.fixture
def pipeline():

    retriever = MagicMock()
    llm = MagicMock()

    return RAGPipeline(retriever, llm)


def test_successful_question_answering(pipeline):

    pipeline.retriever.retrieve.return_value = [
        {
            "score": 0.92,
            "chunk": {
                "chunk_id": 1,
                "text": "Payment must be completed within 30 days.",
                "source": "contract.pdf",
                "page": 2
            }
        }
    ]

    pipeline.llm.generate_answer.return_value = (
        "Payment is due within 30 days."
    )

    result = pipeline.ask(
        "What is the payment deadline?"
    )

    assert result["answer"] == "Payment is due within 30 days."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["file"] == "contract.pdf"
    assert result["sources"][0]["page"] == 2


def test_no_retrieved_documents(pipeline):

    pipeline.retriever.retrieve.return_value = []

    result = pipeline.ask("What is the payment deadline?")

    assert "not found" in result["answer"].lower()
    assert result["sources"] == []

    pipeline.llm.generate_answer.assert_not_called()


def test_empty_question(pipeline):

    with pytest.raises(ValueError):

        pipeline.ask("")


def test_invalid_question(pipeline):

    with pytest.raises(TypeError):

        pipeline.ask(123)


def test_invalid_top_k(pipeline):

    with pytest.raises(ValueError):

        pipeline.ask(
            "What is the payment deadline?",
            top_k=0
        )


def test_duplicate_sources(pipeline):

    chunk = {
        "chunk_id": 1,
        "text": "Payment is due within 30 days.",
        "source": "contract.pdf",
        "page": 2
    }

    pipeline.retriever.retrieve.return_value = [
        {"score": 0.92, "chunk": chunk},
        {"score": 0.88, "chunk": chunk}
    ]

    pipeline.llm.generate_answer.return_value = "Payment is due within 30 days."

    result = pipeline.ask("What is the payment deadline?")
    print(result["sources"])
    assert len(result["sources"]) == 1