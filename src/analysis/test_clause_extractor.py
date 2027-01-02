from src.ingestion.process_document import process_document
from src.generation.llm import GeminiLLM
from src.analysis.clause_extractor import ContractClauseExtractor


def main():
    file_path = "data/raw/sample_contract.pdf"

    # Step 1: Process the contract
    records = process_document(file_path)

    if not records:
        raise ValueError("No contract content found.")

    contract_text = "\n".join(
        record["text"] for record in records
    )

    # Step 2: Initialize Gemini
    llm = GeminiLLM()

    # Step 3: Initialize clause extractor
    extractor = ContractClauseExtractor(llm)

    # Step 4: Extract clauses
    extracted_clauses = extractor.extract_clauses(
        contract_text
    )

    # Step 5: Display results
    print("\n========== CLAUSEIQ: CLAUSE EXTRACTION ==========\n")

    for clause, content in extracted_clauses.items():
        print(f"\n{clause.upper().replace('_', ' ')}")
        print("-" * 50)
        print(content if content else "Not found in contract.")

    print("\n========== EXTRACTION COMPLETED ==========")


if __name__ == "__main__":
    main()