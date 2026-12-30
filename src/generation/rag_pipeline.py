
from src.retrieval.retriever import ContractRetriever
from src.generation.llm import GeminiLLM


class RAGPipeline:
    """
    Complete Retrieval-Augmented Generation pipeline
    for contract question answering.
    """

    def __init__(
        self,
        retriever: ContractRetriever,
        llm: GeminiLLM
    ):
        self.retriever = retriever
        self.llm = llm

    def ask(
        self,
        question: str,
        top_k: int = 5
    ) -> dict:
        """
        Retrieve relevant contract chunks and generate
        an answer using Gemini.
        """

        # Validate question
        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        # Validate top_k
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Step 1: Retrieve relevant contract chunks
        retrieved_results = self.retriever.retrieve(
            query=question,
            top_k=top_k
        )

        # Step 2: Handle missing evidence
        if not retrieved_results:
            return {
                "question": question,
                "answer": (
                    "The requested information was not found "
                    "in the available contract documents."
                ),
                "sources": [],
                "retrieved_chunks": []
            }

        # Step 3: Generate answer using Gemini
        answer = self.llm.generate_answer(
            question=question,
            retrieved_results=retrieved_results
        )

        # Step 4: Extract unique source information
        sources = []
        seen_sources = set()

        for result in retrieved_results:

            chunk = result["chunk"]

            source = {
                "file": chunk.get("source"),
                "page": chunk.get("page"),
                "paragraph": chunk.get("paragraph"),
                "chunk_id": chunk.get("chunk_id"),
                "similarity_score": result.get("score")
            }

            # Create a unique identifier for each source
            source_key = (
                source["file"],
                source["page"],
                source["paragraph"],
                source["chunk_id"]
            )

            # Avoid duplicate source references
            if source_key not in seen_sources:

                sources.append(source)

                seen_sources.add(source_key)

        # Step 5: Return structured response
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_results
        }
