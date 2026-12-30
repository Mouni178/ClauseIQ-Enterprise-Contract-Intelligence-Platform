
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Generate numerical embeddings for contract text chunks.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.model_name = model_name

        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        print("Embedding model loaded successfully.")

    def generate_embeddings(
        self,
        chunks: list[dict[str, Any]]
    ) -> np.ndarray:
        """
        Convert contract chunks into normalized embedding vectors.

        Returns:
            A NumPy array containing one vector per chunk.
        """

        if not chunks:
            raise ValueError("No chunks provided for embedding generation.")

        texts = []

        for chunk in chunks:
            text = chunk.get("text", "").strip()

            if not text:
                raise ValueError(
                    f"Chunk {chunk.get('chunk_id')} contains empty text."
                )

            texts.append(text)

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        return embeddings


if __name__ == "__main__":

    sample_chunks = [
        {
            "chunk_id": 0,
            "text": "Payment must be completed within 30 days."
        },
        {
            "chunk_id": 1,
            "text": "The invoice should be paid within one month."
        },
        {
            "chunk_id": 2,
            "text": "Either party can terminate the agreement."
        }
    ]

    generator = EmbeddingGenerator()

    vectors = generator.generate_embeddings(sample_chunks)

    print("\nEMBEDDING GENERATION SUCCESSFUL")
    print("-" * 50)

    print("Number of chunks:", len(sample_chunks))
    print("Embedding shape:", vectors.shape)
    print("Vector dimensions:", vectors.shape[1])

    print("\nFirst embedding preview:")
    print(vectors[0][:10])
