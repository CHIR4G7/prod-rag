import logging
import time
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from app.naive_rag_agent import graph as naive_rag_graph
from app.corrective_rag_agent import graph as corrective_rag_graph
from app.config import AppEnv, get_settings
from app.ingestion import ingest_s3_object
from app.models import ChatRequest, ChatResponse, EvidenceChunk, ErrorResponse, HealthResponse, IngestRequest, IngestResponse, UploadResponse
from app.logging_config import setup_logging
from app.storage import upload_to_s3

settings = get_settings()

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="prod-rag",
    version="0.1.0",
    description="Production RAG service API",
    docs_url="/docs" if settings.app_env.value != "prod" else None,
    redoc_url="/redoc" if settings.app_env.value != "prod" else None,
)


@app.get("/health")
def health_check():
    return HealthResponse(
        environment=settings.app_env.value,
        checks={}
    )


@app.post("/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)):
    if not settings.s3_bucket_name:
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                error="s3_bucket_not_configured",
                detail="S3_BUCKET_NAME is not set"
            ).model_dump()
        )

    content = file.file.read()
    s3_key = f"{uuid4()}-{file.filename}"

    try:
        upload_to_s3(settings.s3_bucket_name, s3_key, content)
    except Exception as e:
        logger.exception("Failed to upload %s to S3", file.filename)
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(error="upload_failed", detail=str(e)).model_dump()
        )

    return UploadResponse(
        s3_key=s3_key,
        filename=file.filename,
        size_bytes=len(content)
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest_document(request: IngestRequest):
    bucket = request.s3_bucket or settings.s3_bucket_name
    if not bucket:
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                error="s3_bucket_not_configured",
                detail="Neither request.s3_bucket nor S3_BUCKET_NAME is set"
            ).model_dump()
        )

    start = time.perf_counter()
    try:
        result = ingest_s3_object(bucket, request.s3_key)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=ErrorResponse(error="s3_object_not_found", detail=str(e)).model_dump()
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(error="unsupported_file_type", detail=str(e)).model_dump()
        )
    except Exception as e:
        logger.exception("Failed to ingest %s from bucket %s", request.s3_key, bucket)
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(error="ingest_failed", detail=str(e)).model_dump()
        )
    elapsed_ms = (time.perf_counter() - start) * 1000

    return IngestResponse(
        s3_key=result["source"],
        chunks_created=result["chunks_created"],
        processing_time_ms=elapsed_ms
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    initial_state_for_naive_rag = {
        "messages": [],
        "error": None,
        "retry_count": 0,
        "model_used": "",
        "query": request.message,
        "context": None,
        "sources": None,
        "documents": request.documents,
        "security_notes": None,
    }

    initial_state_for_corrective_rag = {
        "messages": [],
        "error": None,
        "retry_count": 0,
        "model_used": "",
        "query": request.message,
        "context": None,
        "sources": None,
        "documents": request.documents,
        "security_notes": None,
        "evidences":None,
        "retrieved_docs":None,
        "needs_rewrite":None
    }

    start = time.perf_counter()
    try:
        final_state = corrective_rag_graph.invoke(initial_state_for_corrective_rag)
    except Exception as e:
        logger.exception("Agent graph failed for thread %s", request.thread_id)
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(error="agent_failed", detail=str(e)).model_dump()
        )
    elapsed_ms = (time.perf_counter() - start) * 1000

    return ChatResponse(
        response=final_state["messages"][-1].content,
        thread_id=request.thread_id,
        model_user=final_state["model_used"],
        ollama_used=settings.use_ollama and settings.app_env == AppEnv.dev,
        cached=False,
        processing_time_ms=elapsed_ms
        ,evidences=[EvidenceChunk(**chunk) for chunk in (final_state.get("evidences") or [])]
    )
