import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src.ingestion.process_document import process_document
from src.generation.llm import GeminiLLM
from src.generation.rag_pipeline import RAGPipeline

from src.retrieval.search_contract import load_retriever

from src.analysis.contract_summarizer import ContractSummarizer
from src.analysis.clause_extractor import ContractClauseExtractor
from src.analysis.risk_analyzer import ContractRiskAnalyzer
from src.analysis.contract_comparator import ContractComparator


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting ClauseIQ API.")

    app.state.llm = GeminiLLM()

    logger.info("ClauseIQ API initialized.")

    yield

    logger.info("Shutting down ClauseIQ API.")


app = FastAPI(
    title="ClauseIQ API",
    description=(
        "Enterprise Contract Intelligence API powered by "
        "GenAI, RAG and semantic retrieval."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

async def extract_contract_text(file: UploadFile) -> str:

    filename = file.filename or ""

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_file.write(content)
            temp_path = temp_file.name

        records = process_document(temp_path)

        if not records:
            raise HTTPException(
                status_code=422,
                detail="No readable contract content found."
            )

        contract_text = "\n".join(
            record["text"]
            for record in records
            if record.get("text")
        )

        if not contract_text.strip():
            raise HTTPException(
                status_code=422,
                detail="Contract contains no readable text."
            )

        return contract_text

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("Document processing failed.")

        raise HTTPException(
            status_code=422,
            detail="Could not process the uploaded contract."
        ) from error

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def get_llm():

    llm = getattr(app.state, "llm", None)

    if llm is None:
        raise HTTPException(
            status_code=503,
            detail="LLM service is not initialized."
        )

    return llm


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "application": "ClauseIQ",
        "description": "Enterprise Contract Intelligence Platform",
        "version": "1.0.0",
        "status": "running"
    }


# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "ClauseIQ"
    }


# --------------------------------------------------
# ASK QUESTIONS - RAG
# --------------------------------------------------

@app.post("/ask")
async def ask_contract_question(
    question: str,
    file: UploadFile = File(...)
):

    contract_text = await extract_contract_text(file)

    llm = get_llm()

    try:

        retriever = load_retriever()

        pipeline = RAGPipeline(
            retriever=retriever,
            llm=llm
        )

        # Build a temporary index for the uploaded document
        from src.preprocessing.chunking import create_chunks
        from src.embeddings.embedding_model import EmbeddingGenerator
        from src.vectorstore.faiss_store import FAISSVectorStore
        from src.retrieval.retriever import ContractRetriever

        records = [{
            "text": contract_text,
            "source": file.filename,
            "page": None
        }]

        chunks = create_chunks(records)

        embedding_generator = EmbeddingGenerator()

        embeddings = embedding_generator.generate_embeddings(chunks)

        vector_store = FAISSVectorStore(
            dimension=embeddings.shape[1]
        )

        vector_store.add_embeddings(embeddings, chunks)

        contract_retriever = ContractRetriever(vector_store)

        pipeline = RAGPipeline(
            retriever=contract_retriever,
            llm=llm
        )

        result = pipeline.ask(question)

        return result

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("Question answering failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not answer the contract question."
        ) from error


# --------------------------------------------------
# CONTRACT SUMMARIZATION
# --------------------------------------------------

@app.post("/summarize")
async def summarize_contract(file: UploadFile = File(...)):

    contract_text = await extract_contract_text(file)

    llm = get_llm()

    try:

        summarizer = ContractSummarizer(llm)

        summary = summarizer.summarize(
            contract_text,
            source_name=file.filename or "Uploaded contract"
        )

        return {
            "filename": file.filename,
            "summary": summary
        }

    except Exception as error:

        logger.exception("Contract summarization failed.")

        raise HTTPException(
            status_code=500,
            detail="Contract summarization failed."
        ) from error


# --------------------------------------------------
# CLAUSE EXTRACTION
# --------------------------------------------------

@app.post("/extract-clauses")
async def extract_clauses(file: UploadFile = File(...)):

    contract_text = await extract_contract_text(file)

    llm = get_llm()

    try:

        extractor = ContractClauseExtractor(llm)

        result = extractor.extract_clauses(contract_text)

        return {
            "filename": file.filename,
            "clauses": result
        }

    except Exception as error:

        logger.exception("Clause extraction failed.")

        raise HTTPException(
            status_code=500,
            detail="Clause extraction failed."
        ) from error


# --------------------------------------------------
# CONTRACT RISK ANALYSIS
# --------------------------------------------------

@app.post("/analyze-risks")
async def analyze_contract_risks(file: UploadFile = File(...)):

    contract_text = await extract_contract_text(file)

    llm = get_llm()

    try:

        analyzer = ContractRiskAnalyzer(llm)

        result = analyzer.analyze_risks(contract_text)

        return {
            "filename": file.filename,
            "risk_analysis": result
        }

    except Exception as error:

        logger.exception("Contract risk analysis failed.")

        raise HTTPException(
            status_code=500,
            detail="Contract risk analysis failed."
        ) from error


# --------------------------------------------------
# CONTRACT COMPARISON
# --------------------------------------------------

@app.post("/compare")
async def compare_contracts(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...)
):

    contract_1 = await extract_contract_text(file1)

    contract_2 = await extract_contract_text(file2)

    llm = get_llm()

    try:

        comparator = ContractComparator(llm)

        result = comparator.compare_contracts(
            contract_1=contract_1,
            contract_2=contract_2
        )

        return {
            "contract_1": file1.filename,
            "contract_2": file2.filename,
            "comparison": result
        }

    except Exception as error:

        logger.exception("Contract comparison failed.")

        raise HTTPException(
            status_code=500,
            detail="Contract comparison failed."
        ) from error