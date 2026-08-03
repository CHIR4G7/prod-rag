from pydantic import BaseModel, Field
from datetime import datetime

class ChatRequest(BaseModel):
    message:str = Field(
        ...,
        min_length=10,
        max_length=10000,
        description="User's message to the agent"
    )
    thread_id:str = Field(
        description="Conversation Thread ID"
    )
    documents:list[str] | None = Field(
        default=None,
        description="Restrict retrieval to these document sources (S3 keys) if provided"
    )


class ChatResponse(BaseModel):
    response:str
    thread_id:str
    model_user:str
    ollama_used:bool
    cached:bool = False
    processing_time_ms: float
    timestamp:str = Field(
        default_factory=lambda:datetime.now()
    )

class HealthResponse(BaseModel):
    status:str = "Healthy"
    environment:str
    version:str = "1.0"
    checks:dict = {}

class MetricsResponse(BaseModel):
    total_requests:int
    total_errors:int
    error_rate:int
    avg_latency_ms:float
    cache_hit_rate:str
    total_input_tokens:int
    total_output_tokens:int


class ErrorResponse(BaseModel):
    error:str
    detail:str | None = None
    request_id:str | None = None

class UploadResponse(BaseModel):
    s3_key:str
    filename:str
    size_bytes:int

class IngestRequest(BaseModel):
    s3_key:str = Field(
        ...,
        description="S3 object key to ingest"
    )
    s3_bucket:str | None = Field(
        default=None,
        description="Overrides settings.s3_bucket_name if provided"
    )

class IngestResponse(BaseModel):
    s3_key:str
    chunks_created:int
    status:str = "completed"
    processing_time_ms:float