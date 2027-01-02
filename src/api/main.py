import logging
import os
import tempfile

from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.ingestion.process_document import process_document
from src.generation.llm import GeminiLLM
from src.generation.rag_pipeline import RAGPipeline

from src.analysis.contract_summarizer import ContractSummarizer
from src.analysis.clause_extractor import ContractClauseExtractor
from src.analysis.risk_analyzer import ContractRiskAnalyzer
from src.analysis.contract_comparator import ContractComparator


# ==========================================
# CONFIGURATION
# ==========================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}

MAX_FILE_SIZE = 10 * 1024 * 1024


# ==========================================
# APPLICATION LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting ClauseIQ API.")

    app.state.llm = GeminiLLM()

    logger.info("Gemini client initialized.")
    logger.info("ClauseIQ API initialized.")

    yield

    logger.info("Shutting down ClauseIQ API.")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="ClauseIQ API",
    description=(
        "Enterprise Contract Intelligence API powered by "
        "GenAI, RAG and semantic retrieval."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# DOCUMENT EXTRACTION
# ==========================================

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

    if len(content) > MAX_FILE_SIZE:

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


# ==========================================
# GEMINI CLIENT
# ==========================================

def get_llm():

    llm = getattr(app.state, "llm", None)

    if llm is None:

        raise HTTPException(
            status_code=503,
            detail="LLM service is not initialized."
        )

    return llm


# ==========================================
# ROOT
# ==========================================

@app.get("/")
def root():

    return {
        "application": "ClauseIQ",
        "description": "Enterprise Contract Intelligence Platform",
        "version": "1.0.0",
        "status": "running"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "ClauseIQ"
    }


# ==========================================
# ASK CONTRACT QUESTIONS - RAG
# ==========================================

@app.post("/ask")
async def ask_contract_question(
    question: str,
    file: UploadFile = File(...)
):

    if not question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    contract_text = await extract_contract_text(file)

    llm = get_llm()

    try:

        logger.info("Starting contract question answering.")

        from src.preprocessing.chunking import create_chunks
        from src.embeddings.embedding_model import EmbeddingGenerator
        from src.vectorstore.faiss_store import FAISSVectorStore
        from src.retrieval.retriever import ContractRetriever

        # Step 1: Prepare document records

        records = [
            {
                "text": contract_text,
                "source": file.filename or "uploaded_contract",
                "page": None,
                "file_type": Path(
                    file.filename or ""
                ).suffix.lower().lstrip(".")
            }
        ]

        logger.info("Document records prepared.")

        # Step 2: Chunk the contract

        chunks = create_chunks(records)

        if not chunks:

            raise ValueError("No document chunks generated.")

        logger.info("Generated %s chunks.", len(chunks))

        # Step 3: Generate embeddings

        embedding_generator = EmbeddingGenerator()

        embeddings = embedding_generator.generate_embeddings(
            chunks
        )

        if embeddings is None or len(embeddings) == 0:

            raise ValueError("Embedding generation failed.")

        logger.info(
            "Embedding generation successful. Shape: %s",
            embeddings.shape
        )

        # Step 4: Create FAISS vector store

        vector_store = FAISSVectorStore(
            dimension=embeddings.shape[1]
        )

        vector_store.add_embeddings(
            embeddings,
            chunks
        )

        logger.info("FAISS vector store created.")

        # Step 5: Create retriever

        retriever = ContractRetriever(
            embedding_generator=embedding_generator,
            vector_store=vector_store
        )

        logger.info("Contract retriever initialized.")

        # Step 6: Create RAG pipeline

        pipeline = RAGPipeline(
            retriever=retriever,
            llm=llm
        )

        logger.info("RAG pipeline initialized.")

        # Step 7: Generate answer

        result = pipeline.ask(question)

        logger.info("Question answered successfully.")

        return result

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("Question answering failed.")

        # TEMPORARY DEBUGGING RESPONSE
        raise HTTPException(
            status_code=500,
            detail=(
                f"DEBUG ERROR: "
                f"{type(error).__name__}: {str(error)}"
            )
        ) from error


# ==========================================
# CONTRACT SUMMARIZATION
# ==========================================

@app.post("/summarize")
async def summarize_contract(
    file: UploadFile = File(...)
):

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


# ==========================================
# CLAUSE EXTRACTION
# ==========================================

@app.post("/extract-clauses")
async def extract_clauses(
    file: UploadFile = File(...)
):

    contract_text = await extract_contract_text(file)

    llm = get_llm()

    try:

        extractor = ContractClauseExtractor(llm)

        result = extractor.extract_clauses(
            contract_text
        )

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


# ==========================================
# CONTRACT RISK ANALYSIS
# ==========================================

@app.post("/analyze-risks")
async def analyze_contract_risks(
    file: UploadFile = File(...)
):

    contract_text = await extract_contract_text(file)

    llm = get_llm()

    try:

        analyzer = ContractRiskAnalyzer(llm)

        result = analyzer.analyze_risks(
            contract_text
        )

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


# ==========================================
# CONTRACT COMPARISON
# ==========================================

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