from unittest.mock import Mock

import pytest

from src.analysis.contract_summarizer import ContractSummarizer


@pytest.fixture
def mock_llm():

    llm = Mock()

    llm.model_name = "gemini-test"

    response = Mock()
    response.text = "# CONTRACT SUMMARY\nThis is a sample summary."

    llm.client.models.generate_content.return_value = response

    return llm


@pytest.fixture
def summarizer(mock_llm):

    return ContractSummarizer(mock_llm)


def test_summarize_returns_summary(summarizer):

    contract_text = (
        "This agreement is between ABC Technologies and XYZ Solutions."
    )

    result = summarizer.summarize(
        contract_text,
        source_name="sample_contract.pdf"
    )

    assert isinstance(result, str)
    assert "CONTRACT SUMMARY" in result


def test_summarize_calls_gemini(summarizer, mock_llm):

    summarizer.summarize(
        "This agreement is between two companies.",
        source_name="sample.pdf"
    )

    mock_llm.client.models.generate_content.assert_called_once()


def test_summarize_includes_contract_content(summarizer, mock_llm):

    contract_text = "Payment must be completed within 30 days."

    summarizer.summarize(
        contract_text,
        source_name="sample.pdf"
    )

    call_args = (
        mock_llm.client.models.generate_content.call_args
    )

    prompt = call_args.kwargs["contents"]

    assert contract_text in prompt
    assert "sample.pdf" in prompt


def test_rejects_empty_contract(summarizer):

    with pytest.raises(ValueError):
        summarizer.summarize("   ")


def test_rejects_non_string_contract(summarizer):

    with pytest.raises(TypeError):
        summarizer.summarize(123)


def test_rejects_empty_source_name(summarizer):

    with pytest.raises(ValueError):
        summarizer.summarize(
            "This is a contract.",
            source_name=""
        )


def test_rejects_non_string_source_name(summarizer):

    with pytest.raises(ValueError):
        summarizer.summarize(
            "This is a contract.",
            source_name=123
        )


def test_rejects_missing_llm():

    with pytest.raises(ValueError):
        ContractSummarizer(None)


def test_handles_empty_gemini_response(mock_llm):

    mock_llm.client.models.generate_content.return_value.text = None

    summarizer = ContractSummarizer(mock_llm)

    with pytest.raises(RuntimeError):
        summarizer.summarize(
            "This is a contract.",
            source_name="sample.pdf"
        )