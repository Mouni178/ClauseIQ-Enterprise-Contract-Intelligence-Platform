import pytest

from src.generation.prompts import (
    SYSTEM_PROMPT,
    format_context,
    build_rag_prompt
)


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


def test_system_prompt_exists():

    assert "Never invent" in SYSTEM_PROMPT


def test_context_formatting():

    context = format_context(sample_results())

    assert "contract.pdf" in context
    assert "Page: 2" in context
    assert "30 days" in context


def test_prompt_contains_question():

    prompt = build_rag_prompt(
        "What is the payment deadline?",
        sample_results()
    )

    assert "What is the payment deadline?" in prompt


def test_prompt_contains_contract_context():

    prompt = build_rag_prompt(
        "What is the payment deadline?",
        sample_results()
    )

    assert "30 days" in prompt


def test_empty_question():

    with pytest.raises(ValueError):

        build_rag_prompt(" ", sample_results())


def test_empty_retrieval_results():

    context = format_context([])

    assert "No relevant contract information" in context


def test_invalid_question_type():

    with pytest.raises(TypeError):

        build_rag_prompt(123, sample_results())