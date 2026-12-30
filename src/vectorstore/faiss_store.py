
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class FAISSVectorStore:
    """
    Store and retrieve contract embeddings using FAISS.
    """

    def __init__(self, dimension: int):

        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.dimension = dimension

        # Exact similarity search using inner product.
        self.index = faiss.IndexIDMap2(
            faiss.IndexFlatIP(dimension)
        )

        # Maps FAISS internal IDs to original contract chunks.
        self.metadata: dict[int, dict[str, Any]] = {}

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        chunks: list[dict[str, Any]]
    ) -> None:
        """
        Add embeddings and their corresponding chunks to FAISS.
        """

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Number of embeddings and chunks must match."
            )

        if len(chunks) == 0:
            raise ValueError("No chunks provided.")

        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Embeddings contain invalid values.")

        # Normalize vectors to support cosine similarity.
        faiss.normalize_L2(embeddings)

        # Assign unique internal IDs.
        start_id = len(self.metadata)

        vector_ids = np.arange(
            start_id,
            start_id + len(chunks),
            dtype=np.int64
        )

        # Add vectors to FAISS.
        self.index.add_with_ids(embeddings, vector_ids)

        # Preserve original chunk information.
        for vector_id, chunk in zip(vector_ids, chunks):

            self.metadata[int(vector_id)] = chunk.copy()

        print(f"Successfully added {len(chunks)} vectors.")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most similar contract chunks.
        """

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.index.ntotal == 0:
            raise ValueError("FAISS index is empty.")

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.shape != (self.dimension,):
            raise ValueError("Query embedding dimension mismatch.")

        if not np.all(np.isfinite(query_embedding)):
            raise ValueError("Query embedding contains invalid values.")

        if np.linalg.norm(query_embedding) == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        query_embedding = query_embedding.reshape(1, -1).copy()

        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, vector_id in zip(scores[0], indices[0]):

            if vector_id == -1:
                continue

            chunk = self.metadata[int(vector_id)]

            results.append({
                "score": float(score),
                "chunk": chunk
            })

        return results

    def save(self, directory: str) -> None:
        """
        Save FAISS index and chunk metadata to disk.
        """

        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)

        index_path = output_dir / "contract_index.faiss"
        metadata_path = output_dir / "metadata.json"

        faiss.write_index(self.index, str(index_path))

        metadata_data = {
            str(key): value
            for key, value in self.metadata.items()
        }

        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(
                metadata_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(f"FAISS index saved to: {index_path}")
        print(f"Metadata saved to: {metadata_path}")

    @classmethod
    def load(cls, directory: str) -> "FAISSVectorStore":
        """
        Load a previously saved FAISS index and metadata.
        """

        input_dir = Path(directory)

        index_path = input_dir / "contract_index.faiss"
        metadata_path = input_dir / "metadata.json"

        if not index_path.exists():
            raise FileNotFoundError(index_path)

        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        index = faiss.read_index(str(index_path))

        store = cls(index.d)

        store.index = index

        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata_data = json.load(file)

        store.metadata = {
            int(key): value
            for key, value in metadata_data.items()
        }

        if store.index.ntotal != len(store.metadata):
            raise ValueError(
                "FAISS index and metadata counts do not match."
            )

        return store


if __name__ == "__main__":

    # Demonstration using sample vectors.
    sample_embeddings = np.array(
        [
            [0.9, 0.1, 0.2],
            [0.1, 0.9, 0.2],
            [0.8, 0.2, 0.1]
        ],
        dtype=np.float32
    )

    sample_chunks = [
        {
            "chunk_id": 0,
            "text": "Payment must be completed within 30 days.",
            "source": "contract.pdf",
            "page": 1
        },
        {
            "chunk_id": 1,
            "text": "Both parties must maintain confidentiality.",
            "source": "contract.pdf",
            "page": 2
        },
        {
            "chunk_id": 2,
            "text": "The invoice payment deadline is 30 days.",
            "source": "contract.pdf",
            "page": 3
        }
    ]

    store = FAISSVectorStore(dimension=3)

    store.add_embeddings(
        sample_embeddings,
        sample_chunks
    )

    query = np.array(
        [0.85, 0.15, 0.2],
        dtype=np.float32
    )

    results = store.search(query, top_k=2)

    print("\nSIMILARITY SEARCH RESULTS")

    for result in results:
        print("\nScore:", result["score"])
        print("Text:", result["chunk"]["text"])
        print("Source:", result["chunk"]["source"])
