import json
from unittest.mock import Mock

import pytest

from src.analysis.clause_extractor import ContractClauseExtractor


@pytest.fixture
def mock_llm():

    llm = Mock()

    llm.generate_content.return_value = json.dumps({
        "payment": "Payment of Rs. 50,000 per month.",
        "confidentiality": "Both parties must maintain confidentiality.",
        "termination": "Either party may terminate with 30 days notice.",
        "liability": "",
        "governing_law": "Laws of India.",
        "services_and_obligations": "XYZ Solutions will provide the agreed services."
    })

    return llm


@pytest.fixture
def extractor(mock_llm):

    return ContractClauseExtractor(mock_llm)


def test_extract_clauses_returns_dictionary(extractor):

    result = extractor.extract_clauses(
        "This is a sample service agreement."
    )

    assert isinstance(result, dict)
    assert len(result) == 6


def test_extract_clauses_returns_all_required_fields(extractor):

    result = extractor.extract_clauses(
        "This is a sample service agreement."
    )

    for clause in extractor.REQUIRED_CLAUSES:
        assert clause in result


def test_extract_clauses_calls_llm(extractor, mock_llm):

    extractor.extract_clauses(
        "This is a sample contract."
    )

    mock_llm.generate_content.assert_called_once()


def test_extract_clauses_rejects_empty_contract(extractor):

    with pytest.raises(ValueError):
        extractor.extract_clauses("   ")


def test_extract_clauses_rejects_non_string_contract(extractor):

    with pytest.raises(TypeError):
        extractor.extract_clauses(123)


def test_extract_clauses_rejects_missing_llm():

    with pytest.raises(ValueError):
        ContractClauseExtractor(None)


def test_extract_clauses_rejects_invalid_json(mock_llm):

    mock_llm.generate_content.return_value = "This is not JSON"

    extractor = ContractClauseExtractor(mock_llm)

    with pytest.raises(ValueError):
        extractor.extract_clauses("Sample contract.")


def test_extract_clauses_rejects_missing_field(mock_llm):

    mock_llm.generate_content.return_value = json.dumps({
        "payment": "Payment terms",
        "confidentiality": "Confidentiality terms"
    })

    extractor = ContractClauseExtractor(mock_llm)

    with pytest.raises(ValueError, match="Missing required clause field"):
        extractor.extract_clauses("Sample contract.")


def test_extract_clauses_rejects_non_string_field(mock_llm):

    mock_llm.generate_content.return_value = json.dumps({
        "payment": 50000,
        "confidentiality": "",
        "termination": "",
        "liability": "",
        "governing_law": "",
        "services_and_obligations": ""
    })

    extractor = ContractClauseExtractor(mock_llm)

    with pytest.raises(ValueError, match="must contain a string"):
        extractor.extract_clauses("Sample contract.")


def test_extract_clauses_rejects_non_dictionary_json(mock_llm):

    mock_llm.generate_content.return_value = json.dumps([
        "Payment",
        "Confidentiality"
    ])

    extractor = ContractClauseExtractor(mock_llm)

    with pytest.raises(ValueError, match="JSON object"):
        extractor.extract_clauses("Sample contract.")