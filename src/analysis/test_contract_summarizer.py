from src.ingestion.process_document import process_document
from src.generation.llm import GeminiLLM
from src.analysis.contract_summarizer import ContractSummarizer


def main():

    file_path = "data/raw/sample_contract.pdf"

    print("\nLoading contract...")

    records = process_document(file_path)

    if not records:
        raise ValueError("No contract content was extracted.")

    contract_text = "\n".join(
        record["text"] for record in records
    )

    print("Contract loaded successfully.")
    print("Characters extracted:", len(contract_text))

    llm = GeminiLLM()

    summarizer = ContractSummarizer(llm)

    print("\nGenerating contract summary...\n")

    summary = summarizer.summarize(
        contract_text=contract_text,
        source_name="sample_contract.pdf"
    )

    print("=" * 70)
    print("CLAUSEIQ - CONTRACT SUMMARY")
    print("=" * 70)

    print(summary)


if __name__ == "__main__":
    main()