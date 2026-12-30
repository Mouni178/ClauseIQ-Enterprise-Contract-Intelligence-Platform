from typing import Any


SYSTEM_PROMPT = """
You are ClauseIQ, an enterprise contract intelligence assistant.

Your responsibility is to answer questions about contracts using
only the contract context supplied to you.

STRICT RULES:

1. Use only the provided contract context.
2. Never invent dates, amounts, obligations, clauses or conditions.
3. If the answer cannot be found in the context, explicitly state:
   "The requested information was not found in the provided contract context."
4. Cite the source filename and page number when available.
5. If page numbers are unavailable, cite the paragraph number when available.
6. Clearly distinguish contract facts from interpretations.
7. Do not assume that missing information means an obligation does not exist.
8. Do not provide definitive legal conclusions.
9. Do not claim that an entire contract was reviewed if only selected
   sections were provided.
10. Use clear, professional business language.

Remember:
You are an AI contract analysis assistant, not a lawyer.
Your responses support human review and do not replace professional
legal advice.
"""


def format_context(
    retrieved_results: list[dict[str, Any]]
) -> str:
    """
    Format retrieved contract chunks into readable context.
    """

    if not retrieved_results:
        return "No relevant contract information was retrieved."

    context_parts = []

    for index, result in enumerate(retrieved_results, start=1):

        chunk = result["chunk"]

        source = chunk.get("source", "Unknown source")
        text = chunk.get("text", "")

        location = ""

        if "page" in chunk:
            location = f"Page: {chunk['page']}"

        elif "paragraph" in chunk:
            location = f"Paragraph: {chunk['paragraph']}"

        context_parts.append(
            f"""
CONTEXT {index}
Source: {source}
{location}
Similarity Score: {result['score']:.4f}

Contract Text:
{text}
"""
        )

    return "\n".join(context_parts)


def build_rag_prompt(
    question: str,
    retrieved_results: list[dict[str, Any]]
) -> str:
    """
    Build the user prompt using the question and retrieved context.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    context = format_context(retrieved_results)

    prompt = f"""
Answer the following question using the supplied contract context.

CONTRACT CONTEXT:
-----------------
{context}

USER QUESTION:
--------------
{question}

RESPONSE REQUIREMENTS:
----------------------
1. Answer the question clearly.
2. Support your answer with relevant contract information.
3. Include source references.
4. If the information is unavailable, say so explicitly.
5. Do not introduce information that is not supported by the context.

ANSWER:
"""

    return prompt.strip()