
from pathlib import Path

from src.ingestion.process_document import process_document
from src.preprocessing.chunking import create_chunks
from src.embeddings.embedding_model import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore


RAW_DATA_DIR = Path("data/raw")
VECTORSTORE_DIR = Path("artifacts/vectorstore")


def build_index():

    print("\nStarting ClauseIQ document indexing...\n")

    # Step 1: Find contract documents
    supported_extensions = {".pdf", ".docx"}

    documents = [
        file for file in RAW_DATA_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in supported_extensions
    ]

    if not documents:
        raise FileNotFoundError(
            "No PDF or DOCX contracts found in data/raw."
        )

    all_chunks = []

    # Step 2: Extract and clean documents
    for document in documents:

        print(f"Processing: {document.name}")

        records = process_document(str(document))

        # Step 3: Split into chunks
        chunks = create_chunks(records)

        all_chunks.extend(chunks)

        print(f"Created {len(chunks)} chunks.")

    if not all_chunks:
        raise ValueError("No text chunks were generated.")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Step 4: Generate embeddings
    print("\nGenerating embeddings...")

    embedding_generator = EmbeddingGenerator()

    embeddings = embedding_generator.generate_embeddings(
        all_chunks
    )

    # Step 5: Initialize FAISS vector store
    dimension = embeddings.shape[1]

    vector_store = FAISSVectorStore(
        dimension=dimension
    )

    # Step 6: Store embeddings and metadata
    vector_store.add_embeddings(
        embeddings=embeddings,
        chunks=all_chunks
    )

    # Step 7: Save the vector index
    VECTORSTORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save(str(VECTORSTORE_DIR))

    print("\nIndexing completed successfully!")

    print(f"Documents processed: {len(documents)}")
    print(f"Total chunks indexed: {len(all_chunks)}")
    print(f"Embedding dimensions: {dimension}")
    print(f"Index location: {VECTORSTORE_DIR}")


if __name__ == "__main__":

    build_index()
