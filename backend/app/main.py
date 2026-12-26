from fastapi import FastAPI

from app.routes.chat import router as chat_router


app = FastAPI(
    title="FinBase Customer Support Assistant",
    description=(
        "A retrieval-augmented customer support API "
        "for answering questions using the FinBase knowledge base."
    ),
    version="1.0.0",
)

app.include_router(chat_router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return the application's health status."""
    return {"status": "healthy"}