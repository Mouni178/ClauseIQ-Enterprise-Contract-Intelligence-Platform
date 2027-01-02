import os
import time
import logging

from dotenv import load_dotenv
from google import genai
from google.genai import errors

from src.generation.prompts import SYSTEM_PROMPT, build_rag_prompt


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


class GeminiLLM:
    """
    Centralized Gemini LLM integration for ClauseIQ.

    Features:
    - Environment-based API key configuration
    - Reusable content generation
    - Automatic retry for temporary API failures
    - RAG answer generation
    - Input and response validation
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

        self.max_retries = 3
        self.initial_retry_delay = 2

        logger.info(
            "Gemini client initialized using model: %s",
            self.model_name
        )

    def _generate_with_retry(
        self,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.2
    ):
        
        """
        Generate content with retry handling for temporary failures.
        """
        if not hasattr(self, "max_retries"):
            self.max_retries = 3
        
        if not hasattr(self, "initial_retry_delay"):
            self.initial_retry_delay = 2
        for attempt in range(self.max_retries):

            try:

                logger.info(
                    "Sending request to Gemini. Attempt %s/%s",
                    attempt + 1,
                    self.max_retries
                )

                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config={
                        "system_instruction": system_instruction,
                        "temperature": temperature
                    }
                )

                return response

            except errors.APIError as error:

                status_code = getattr(error, "code", None)

                retryable_codes = [429, 500, 502, 503, 504]

                if status_code not in retryable_codes:
                    logger.exception("Non-retryable Gemini API error.")
                    raise

                if attempt == self.max_retries - 1:
                    logger.exception(
                        "Gemini API failed after all retry attempts."
                    )
                    raise

                delay = self.initial_retry_delay * (2 ** attempt)

                logger.warning(
                    "Temporary Gemini API error: %s. "
                    "Retrying in %s seconds.",
                    status_code,
                    delay
                )

                time.sleep(delay)

            except (TimeoutError, ConnectionError):

                if attempt == self.max_retries - 1:
                    logger.exception(
                        "Network request failed after all retry attempts."
                    )
                    raise

                delay = self.initial_retry_delay * (2 ** attempt)

                logger.warning(
                    "Network error. Retrying in %s seconds.",
                    delay
                )

                time.sleep(delay)

        raise RuntimeError("Gemini generation failed.")

    def generate_content(
        self,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.2
    ) -> str:
        """
        Generate reusable text content using Gemini.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if (
            not isinstance(system_instruction, str)
            or not system_instruction.strip()
        ):
            raise ValueError("System instruction cannot be empty.")

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):
            raise ValueError("Temperature must be between 0 and 2.")

        response = self._generate_with_retry(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text.strip()

    def generate_answer(
        self,
        question: str,
        retrieved_results: list[dict]
    ) -> str:
        """
        Generate a grounded answer using retrieved contract passages.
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

        return self.generate_content(
            prompt=user_prompt,
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2
        )