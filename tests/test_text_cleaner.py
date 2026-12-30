
from src.ingestion.text_cleaner import clean_text


def test_remove_extra_spaces():
    assert clean_text("Hello     World") == "Hello World"


def test_remove_extra_blank_lines():
    assert clean_text("Hello\n\n\n\nWorld") == "Hello\n\nWorld"


def test_preserve_currency():
    assert "₹50,000" in clean_text("Payment is ₹50,000")


def test_preserve_legal_clause():
    text = "Clause 5.2: Termination within 30 days."
    assert clean_text(text) == text


def test_empty_text():
    assert clean_text("") == ""


def test_non_string_input():
    try:
        clean_text(123)
        assert False, "Expected TypeError"
    except TypeError:
        pass
