import json
import pytest
from unittest.mock import Mock

from src.analysis.contract_comparator import ContractComparator


@pytest.fixture
def mock_llm():
    return Mock()


@pytest.fixture
def comparator(mock_llm):
    return ContractComparator(mock_llm)


@pytest.fixture
def valid_response():
    return {
        "similarities": [
            "Both contracts contain confidentiality provisions."
        ],
        "differences": [
            {
                "category": "Payment",
                "contract_1": "₹50,000 per month",
                "contract_2": "₹60,000 per month",
                "significance": "Different monthly payment obligations."
            }
        ],
        "missing_in_contract_1": [],
        "missing_in_contract_2": ["Liability clause"],
        "review_recommendations": [
            "Review the different payment amounts."
        ]
    }


def test_initialization(mock_llm):
    result = ContractComparator(mock_llm)
    assert result.llm is mock_llm


def test_missing_llm():
    with pytest.raises(ValueError):
        ContractComparator(None)


def test_successful_comparison(comparator, mock_llm, valid_response):
    mock_llm.generate_content.return_value = json.dumps(valid_response)

    result = comparator.compare_contracts(
        "Contract one",
        "Contract two"
    )

    assert result == valid_response
    mock_llm.generate_content.assert_called_once()


def test_empty_contract_1(comparator):
    with pytest.raises(ValueError):
        comparator.compare_contracts("", "Contract two")


def test_empty_contract_2(comparator):
    with pytest.raises(ValueError):
        comparator.compare_contracts("Contract one", "")


def test_non_string_contract_1(comparator):
    with pytest.raises(TypeError):
        comparator.compare_contracts(123, "Contract two")


def test_non_string_contract_2(comparator):
    with pytest.raises(TypeError):
        comparator.compare_contracts("Contract one", 123)


def test_invalid_json(comparator, mock_llm):
    mock_llm.generate_content.return_value = "Invalid JSON"

    with pytest.raises(ValueError):
        comparator.compare_contracts("Contract one", "Contract two")


def test_missing_required_field(comparator, mock_llm):
    mock_llm.generate_content.return_value = json.dumps({
        "similarities": [],
        "differences": [],
        "missing_in_contract_1": [],
        "missing_in_contract_2": []
    })

    with pytest.raises(ValueError):
        comparator.compare_contracts("Contract one", "Contract two")


def test_fields_must_be_lists(comparator, mock_llm):
    invalid = {
        "similarities": "Same terms",
        "differences": [],
        "missing_in_contract_1": [],
        "missing_in_contract_2": [],
        "review_recommendations": []
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        comparator.compare_contracts("Contract one", "Contract two")


def test_invalid_difference_object(comparator, mock_llm):
    invalid = {
        "similarities": [],
        "differences": ["Invalid difference"],
        "missing_in_contract_1": [],
        "missing_in_contract_2": [],
        "review_recommendations": []
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        comparator.compare_contracts("Contract one", "Contract two")


def test_missing_difference_field(comparator, mock_llm):
    invalid = {
        "similarities": [],
        "differences": [
            {
                "category": "Payment",
                "contract_1": "₹50,000",
                "contract_2": "₹60,000"
            }
        ],
        "missing_in_contract_1": [],
        "missing_in_contract_2": [],
        "review_recommendations": []
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        comparator.compare_contracts("Contract one", "Contract two")


def test_markdown_json_response(comparator, mock_llm, valid_response):
    mock_llm.generate_content.return_value = (
        "```json\n" + json.dumps(valid_response) + "\n```"
    )

    result = comparator.compare_contracts(
        "Contract one",
        "Contract two"
    )

    assert result == valid_response


def test_empty_difference_field(comparator, mock_llm):
    invalid = {
        "similarities": [],
        "differences": [
            {
                "category": "",
                "contract_1": "₹50,000",
                "contract_2": "₹60,000",
                "significance": "Different payment amounts."
            }
        ],
        "missing_in_contract_1": [],
        "missing_in_contract_2": [],
        "review_recommendations": []
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        comparator.compare_contracts("Contract one", "Contract two")