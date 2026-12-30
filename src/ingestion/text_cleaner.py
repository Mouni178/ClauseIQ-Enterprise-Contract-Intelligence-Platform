
import re
import unicodedata


def normalize_unicode(text: str) -> str:
    """
    Normalize Unicode characters into a consistent representation.
    """
    return unicodedata.normalize("NFKC", text)


def remove_control_characters(text: str) -> str:
    """
    Remove unwanted control characters while preserving
    newlines and tabs for further processing.
    """
    return "".join(
        char
        for char in text
        if unicodedata.category(char) != "Cc"
        or char in "\n\t"
    )


def clean_text(text: str) -> str:
    """
    Clean extracted contract text without removing
    meaningful legal information.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        return ""

    # Normalize Unicode characters
    text = normalize_unicode(text)

    # Remove unwanted control characters
    text = remove_control_characters(text)

    # Standardize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove extra spaces and tabs within lines
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the beginning and end of lines
    lines = [line.strip() for line in text.split("\n")]

    # Keep at most one blank line between paragraphs
    cleaned_lines = []
    previous_blank = False

    for line in lines:
        if not line:
            if not previous_blank and cleaned_lines:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()


if __name__ == "__main__":

    sample_text = """
    PAYMENT     TERMS


    The    company
    shall pay       ₹50,000 within 30 days.

    """

    cleaned = clean_text(sample_text)

    print("Original Text:")
    print(sample_text)

    print("\nCleaned Text:")
    print(cleaned)
