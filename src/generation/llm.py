
import os

from dotenv import load_dotenv
from google import genai

from src.generation.prompts import SYSTEM_PROMPT, build_rag_prompt


class GeminiLLM:
    """
    Integrate Google Gemini with the ClauseIQ RAG pipeline.
    """

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Configure it in your .env file."
            )

        self.model_name = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        )

        self.client = genai.Client(api_key=api_key)

    def generate_answer(
        self,
        question: str,
        retrieved_results: list[dict]
    ) -> str:
        """
        Generate an answer grounded in retrieved contract context.
        """

        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not retrieved_results:
            return (
                "The requested information was not found "
                "in the retrieved contract context."
            )

        user_prompt = build_rag_prompt(
            question,
            retrieved_results
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config={
                "system_instruction": SYSTEM_PROMPT,
                "temperature": 0.2,
            }
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text.strip()
