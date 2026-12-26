from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routes.chat import chat, router as chat_router
from app.schemas.chat_schema import ChatRequest, ChatResponse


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
    """Return the application's health status."""
    return {"status": "healthy"}