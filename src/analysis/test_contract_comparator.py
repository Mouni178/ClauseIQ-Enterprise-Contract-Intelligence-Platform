from src.ingestion.process_document import process_document
from src.generation.llm import GeminiLLM
from src.analysis.contract_comparator import ContractComparator


def load_contract(file_path):
    records = process_document(file_path)

    if not records:
        raise ValueError(f"No content found in {file_path}")

    return "\n".join(record["text"] for record in records)


def main():

    contract_1_path = "data/raw/sample_contract.pdf"
    contract_2_path = "data/raw/sample_contract_2.pdf"

    print("\nLoading Contract 1...")
    contract_1 = load_contract(contract_1_path)

    print("Loading Contract 2...")
    contract_2 = load_contract(contract_2_path)

    llm = GeminiLLM()

    comparator = ContractComparator(llm)

    print("\nComparing contracts using Gemini...")

    results = comparator.compare_contracts(
        contract_1=contract_1,
        contract_2=contract_2
    )

    print("\n========== CLAUSEIQ CONTRACT COMPARISON ==========")

    print("\nSIMILARITIES")
    for item in results["similarities"]:
        print(f"- {item}")

    print("\nDIFFERENCES")
    for item in results["differences"]:
        print(f"\nCategory: {item['category']}")
        print(f"Contract 1: {item['contract_1']}")
        print(f"Contract 2: {item['contract_2']}")
        print(f"Significance: {item['significance']}")

    print("\nMISSING IN CONTRACT 1")
    for item in results["missing_in_contract_1"]:
        print(f"- {item}")

    print("\nMISSING IN CONTRACT 2")
    for item in results["missing_in_contract_2"]:
        print(f"- {item}")

    print("\nREVIEW RECOMMENDATIONS")
    for item in results["review_recommendations"]:
        print(f"- {item}")

    print("\n========== COMPARISON COMPLETED ==========")


if __name__ == "__main__":
    main()