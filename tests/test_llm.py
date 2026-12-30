
from unittest.mock import MagicMock

import pytest

from src.generation.llm import GeminiLLM


def create_llm():

    llm = GeminiLLM.__new__(GeminiLLM)

    llm.model_name = "test-model"
    llm.client = MagicMock()

    return llm


def sample_results():

    return [
        {
            "score": 0.95,
            "chunk": {
                "chunk_id": 0,
                "text": "Payment must be completed within 30 days.",
                "source": "contract.pdf",
                "page": 2
            }
        }
    ]


def test_generate_answer():

    llm = create_llm()

    mock_response = MagicMock()
    mock_response.text = (
        "Payment must be completed within 30 days. "
        "Source: contract.pdf, page 2."
    )

    llm.client.models.generate_content.return_value = mock_response

    answer = llm.generate_answer(
        "What is the payment deadline?",
        sample_results()
    )

    assert "30 days" in answer


def test_empty_question():

    llm = create_llm()

    with pytest.raises(ValueError):

        llm.generate_answer(
            "",
            sample_results()
        )


def test_invalid_question():

    llm = create_llm()

    with pytest.raises(TypeError):

        llm.generate_answer(
            123,
            sample_results()
        )


def test_no_retrieved_results():

    llm = create_llm()

    answer = llm.generate_answer(
        "What is the payment deadline?",
        []
    )

    assert "not found" in answer.lower()

    llm.client.models.generate_content.assert_not_called()


def test_empty_response():

    llm = create_llm()

    mock_response = MagicMock()
    mock_response.text = None

    llm.client.models.generate_content.return_value = mock_response

    with pytest.raises(RuntimeError):

        llm.generate_answer(
            "What is the payment deadline?",
            sample_results()
        )
