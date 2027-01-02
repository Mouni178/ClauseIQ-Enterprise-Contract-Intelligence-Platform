import json
import pytest
from unittest.mock import Mock

from src.analysis.risk_analyzer import ContractRiskAnalyzer


@pytest.fixture
def mock_llm():
    return Mock()


@pytest.fixture
def analyzer(mock_llm):
    return ContractRiskAnalyzer(mock_llm)


@pytest.fixture
def valid_response():
    return {
        "risks": [
            {
                "category": "Liability",
                "description": "No liability clause was identified.",
                "severity": "High",
                "evidence": "Liability clause is missing.",
                "suggested_action": "Review and consider adding liability provisions."
            }
        ]
    }


def test_analyzer_initialization(mock_llm):
    result = ContractRiskAnalyzer(mock_llm)
    assert result.llm is mock_llm


def test_rejects_missing_llm():
    with pytest.raises(ValueError):
        ContractRiskAnalyzer(None)


def test_rejects_empty_contract(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze_risks("")


def test_rejects_whitespace_contract(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze_risks("   ")


def test_rejects_non_string_contract(analyzer):
    with pytest.raises(TypeError):
        analyzer.analyze_risks(123)


def test_successful_risk_analysis(analyzer, mock_llm, valid_response):
    mock_llm.generate_content.return_value = json.dumps(valid_response)

    result = analyzer.analyze_risks("Sample contract content.")

    assert result == valid_response
    mock_llm.generate_content.assert_called_once()


def test_empty_risk_list(analyzer, mock_llm):
    expected = {"risks": []}

    mock_llm.generate_content.return_value = json.dumps(expected)

    result = analyzer.analyze_risks("Sample contract.")

    assert result == expected


def test_invalid_json(analyzer, mock_llm):
    mock_llm.generate_content.return_value = "Invalid JSON"

    with pytest.raises(ValueError):
        analyzer.analyze_risks("Sample contract.")


def test_missing_risks_field(analyzer, mock_llm):
    mock_llm.generate_content.return_value = json.dumps(
        {"analysis": "No risks"}
    )

    with pytest.raises(ValueError):
        analyzer.analyze_risks("Sample contract.")


def test_risks_must_be_list(analyzer, mock_llm):
    mock_llm.generate_content.return_value = json.dumps(
        {"risks": "No risks"}
    )

    with pytest.raises(ValueError):
        analyzer.analyze_risks("Sample contract.")


def test_missing_risk_field(analyzer, mock_llm):
    invalid = {
        "risks": [
            {
                "category": "Payment",
                "description": "Payment terms unclear."
            }
        ]
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        analyzer.analyze_risks("Sample contract.")


def test_invalid_severity(analyzer, mock_llm):
    invalid = {
        "risks": [
            {
                "category": "Payment",
                "description": "Payment terms unclear.",
                "severity": "Critical",
                "evidence": "Payment clause.",
                "suggested_action": "Review payment terms."
            }
        ]
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        analyzer.analyze_risks("Sample contract.")


def test_non_string_risk_field(analyzer, mock_llm):
    invalid = {
        "risks": [
            {
                "category": "Payment",
                "description": "Payment terms unclear.",
                "severity": "High",
                "evidence": 123,
                "suggested_action": "Review payment terms."
            }
        ]
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        analyzer.analyze_risks("Sample contract.")


def test_markdown_json_response(analyzer, mock_llm, valid_response):
    mock_llm.generate_content.return_value = (
        "```json\n"
        + json.dumps(valid_response)
        + "\n```"
    )

    result = analyzer.analyze_risks("Sample contract.")

    assert result == valid_response


def test_empty_risk_field(analyzer, mock_llm):
    invalid = {
        "risks": [
            {
                "category": "",
                "description": "Missing liability clause.",
                "severity": "High",
                "evidence": "No liability section.",
                "suggested_action": "Review liability provisions."
            }
        ]
    }

    mock_llm.generate_content.return_value = json.dumps(invalid)

    with pytest.raises(ValueError):
        analyzer.analyze_risks("Sample contract.")