import logging
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.routes.chat import chat, router as chat_router
from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.services.vector_store import get_vector_store


logger = logging.getLogger(__name__)


settings = get_settings()

app = FastAPI(
    title="FinBase Customer Support Assistant",
    description=(
        "A retrieval-augmented customer support API "
        "for answering questions using the FinBase knowledge base."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
def chat_api(request: ChatRequest) -> ChatResponse:
    """Answer a customer question. Same handler as POST /chat."""
    return chat(request)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return the application's liveness status."""
    return {"status": "healthy"}


@app.get("/ready", tags=["Health"])
def readiness_check() -> Any:
    """Check configured services and indexed knowledge-base readiness."""
    current_settings = get_settings()
    groq_key = current_settings.groq_api_key

    checks: dict[str, Any] = {
        "groq_configured": bool(
            groq_key is not None
            and groq_key.get_secret_value().strip()
        ),
    }

    try:
        vector_count = get_vector_store().count()
        checks["pinecone_ready"] = vector_count > 0
        checks["vector_count"] = vector_count
    except Exception:
        logger.exception("Readiness check failed for vector store.")
        checks["pinecone_ready"] = False
        checks["vector_count"] = 0

    ready = checks["groq_configured"] and checks["pinecone_ready"]
    body = {
        "status": "ready" if ready else "not_ready",
        "checks": checks,
    }

    if not ready:
        return JSONResponse(status_code=503, content=body)

    return body