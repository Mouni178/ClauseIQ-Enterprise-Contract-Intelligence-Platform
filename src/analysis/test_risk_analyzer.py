from src.ingestion.process_document import process_document
from src.generation.llm import GeminiLLM
from src.analysis.risk_analyzer import ContractRiskAnalyzer


def main():

    file_path = "data/raw/sample_contract.pdf"

    # Step 1: Load and process contract
    records = process_document(file_path)

    if not records:
        raise ValueError("No contract content found.")

    contract_text = "\n".join(
        record["text"] for record in records
    )

    # Step 2: Initialize Gemini
    llm = GeminiLLM()

    # Step 3: Initialize risk analyzer
    analyzer = ContractRiskAnalyzer(llm)

    # Step 4: Analyze contract risks
    results = analyzer.analyze_risks(contract_text)

    # Step 5: Display results
    print("\n========== CLAUSEIQ: CONTRACT RISK ANALYSIS ==========\n")

    risks = results["risks"]

    if not risks:
        print("No potential risks identified.")
    else:
        for index, risk in enumerate(risks, start=1):

            print(f"\nRISK {index}")
            print("=" * 50)

            print(f"Category: {risk['category']}")
            print(f"Severity: {risk['severity']}")
            print(f"Description: {risk['description']}")
            print(f"Evidence: {risk['evidence']}")
            print(f"Suggested Action: {risk['suggested_action']}")

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()